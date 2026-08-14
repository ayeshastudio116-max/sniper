"""PHASE 4 - Replica strategy + honest backtest against the target bot.

Turns the Phase-3 predictor into a token-selection strategy and compares it
with the target wallet's actual behavior over the same chronological periods.

Leakage rules enforced here:
  * Entry decisions use only features computed at or before ``t_decision``
    (the deployment moment). An automated assertion ``max(feature_info_time)
    <= t_decision`` is run and the pipeline STOPS if it fails.
  * Thresholds, the exit rule and the final strategy are selected on the
    VALIDATION period only; the held-out TEST period is evaluated once at the
    end, after all parameters are locked.
  * The test outcome is never used to tune any parameter.

Usage:
    python -m src.backtest [--data DIR] [--capital 1000.0]
                           [--fee-per-trade 0.0001] [--priority-fee 0.0005]
                           [--slippage 0.005] [--hold-hours 24]
                           [--fixed-size NONE] [--verbose]

Outputs (tables/): replica_scores.csv, strategy_evaluation.csv,
  backtest_locked_params.csv, entry_feasibility.csv,
  entry_feasibility_detail.csv, replica_trades.parquet,
  replica_performance.csv, competitor_performance.csv,
  competitor_exit_analysis.csv, token_overlap.csv, threshold_sensitivity.csv,
  entry_delay_sensitivity.csv, cost_sensitivity.csv, competitor_vs_replica.csv
Outputs (figures/backtest/): 12 charts + report (reports/backtest_report.md)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (DATA_DIR, FIGURES_DIR, REPORTS_DIR, TABLES_DIR,
                        SLOT_TIME_SECONDS, TARGET_WALLET)
from src.metrics import (competitor_exit_analysis, drawdown_curve,
                         equity_path, full_stats, max_drawdown,
                         selection_overlap)
from src.modeling import AUDIT_PATH, load_dataset, verify_split
from src.strategy import (STRATEGY_PRESETS, evaluate_strategy,
                          load_final_pipeline, load_split,
                          phase3_operating_threshold, position_sizes,
                          replica_scores, select_final_strategy,
                          strategy_thresholds, to_epoch_seconds,
                          verify_feature_match)

logger = logging.getLogger("backtest")

BT_FIGS = FIGURES_DIR / "backtest"

TRADE_COLUMNS = [
    "token", "deployer", "deployment_time", "deployment_slot", "strategy",
    "threshold", "entry_delay", "entry_time", "entry_slot", "entry_price",
    "exit_time", "exit_price", "position_size", "gross_pnl", "fees", "net_pnl",
    "roi", "hold_time", "bot_bought",
]


# --------------------------------------------------------------------------- #
# Price data
# --------------------------------------------------------------------------- #
class PriceData:
    """Candle price lookup per token (closest price observable at/before t)."""

    def __init__(self, candles: pd.DataFrame) -> None:
        self.candles = candles.sort_values(["mint", "time"])
        self.mints = self.candles["mint"].to_numpy()
        self.times = self.candles["time"].to_numpy()
        self.prices = self.candles["price"].to_numpy()
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _arrays(self, mint: str) -> tuple[np.ndarray, np.ndarray]:
        hit = self._cache.get(mint)
        if hit is None:
            mask = self.mints == mint
            hit = (self.times[mask], self.prices[mask])
            self._cache[mint] = hit
        return hit

    def price_at(self, mint: str, t: float) -> float | None:
        times, prices = self._arrays(mint)
        if len(times) == 0:
            return None
        i = int(np.searchsorted(times, t, side="right") - 1)
        return None if i < 0 else float(prices[i])

    def lookup(self, mints: np.ndarray, ts: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized closest price and candle time at/before each t.

        Returns ``(prices, candle_times)``; NaN marks tokens with no candle at
        or before the requested time (dropped downstream as unavailable).
        """
        prices_out = np.full(len(ts), np.nan)
        times_out = np.full(len(ts), np.nan)
        for i in range(len(ts)):
            times, prices = self._arrays(mints[i])
            j = int(np.searchsorted(times, ts[i], side="right") - 1)
            if j >= 0:
                times_out[i] = times[j]
                prices_out[i] = prices[j]
        return prices_out, times_out


# --------------------------------------------------------------------------- #
# Backtest runner
# --------------------------------------------------------------------------- #
class BacktestRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.data_dir = Path(args.data)
        self.capital = float(args.capital)
        self.fee_per_trade = float(args.fee_per_trade)
        self.priority_fee = float(args.priority_fee)
        self.slippage = float(args.slippage)
        self.fixed_size = None if args.fixed_size in (None, "", "None") else float(args.fixed_size)
        self.hold_hours = None if args.hold_hours in (None, "", "None") else float(args.hold_hours)
        self.take_profit = None if args.take_profit in (None, "", "None") else float(args.take_profit)
        self.stop_loss = None if args.stop_loss in (None, "", "None") else float(args.stop_loss)
        self.slot_time = SLOT_TIME_SECONDS
        self.replica_perf_df: pd.DataFrame = pd.DataFrame()

    # ------------------------------------------------------------------ #
    # Inputs / verification
    # ------------------------------------------------------------------ #
    def load_inputs(self) -> tuple[pd.DataFrame, list[str], dict[str, pd.DataFrame]]:
        ds = load_dataset()
        feats = [c for c in ds.columns if c not in (
            "token_id", "deployer", "deploy_time", "deploy_slot", "bot_bought")]
        pipeline = load_final_pipeline()
        verify_feature_match(pipeline, feats)
        parts = verify_split(ds)
        self._verify_lookahead(ds)
        logger.info("Inputs verified: %d rows, %d features, pipeline matches.",
                    len(ds), len(feats))
        return ds, feats, parts

    def _verify_lookahead(self, ds: pd.DataFrame) -> None:
        audit = pd.read_csv(AUDIT_PATH)
        if not bool(audit["is_pre_decision"].all()):
            raise RuntimeError("LOOK-AHEAD STOP: post-decision features found in audit.")
        # The audit registers each feature's information source. Symbolic
        # references like "deployment_time" mean "the deployment moment"; any
        # non-symbolic timestamp is parsed directly. We assert that the latest
        # feature information time never exceeds t_decision (= deploy_time).
        src = audit["source_timestamp"].astype(str)
        symbolic = {"deployment_time", "t_decision", "deploy_time"}
        numeric = pd.to_datetime(src.where(~src.isin(symbolic)), errors="coerce")
        t_decision = ds["deploy_time"].min()
        if numeric.notna().any() and numeric.max() > t_decision:
            raise RuntimeError(
                "LOOK-AHEAD STOP: max(feature_information_time) > t_decision "
                f"({numeric.max()} > {t_decision}).")
        unknown = [s for s in src.unique() if s not in symbolic and pd.isna(
            pd.to_datetime(s, errors="coerce"))]
        if unknown:
            raise RuntimeError(
                f"LOOK-AHEAD STOP: unverifiable feature information source: {unknown}")
        logger.info("Look-ahead assertion passed: "
                    "max(feature_information_time) <= t_decision.")
        if not ds["deploy_time"].is_monotonic_increasing:
            raise RuntimeError("Dataset must be sorted by deploy_time.")

    def load_market_data(self) -> dict[str, Any]:
        d = self.data_dir
        deployments = pd.read_parquet(d / "deployments.parquet")
        trades = pd.read_parquet(d / "bot_trades.parquet")
        candles = pd.read_parquet(d / "mcap_candles.parquet")
        if "wallet" in trades.columns:
            trades = trades.loc[trades["wallet"] == TARGET_WALLET].copy()
        trades["_time"] = trades["timestamp"].astype("float64")
        candles["time"] = candles["time"].astype("float64")
        return {"deployments": deployments, "trades": trades,
                "candles": candles, "price": PriceData(candles)}

    # ------------------------------------------------------------------ #
    # Scores + strategy selection (validation only)
    # ------------------------------------------------------------------ #
    def compute_scores(self, ds, feats, pipeline) -> pd.DataFrame:
        scores = replica_scores(ds, pipeline, feats)
        scores["deploy_time_epoch"] = scores["deploy_time"].map(to_epoch_seconds)
        scores["deployer"] = ds["deployer"].to_numpy()
        return scores

    def run_strategy_selection(self, scores: pd.DataFrame,
                               ) -> tuple[str, dict[str, float]]:
        parts = load_split()
        val_scores = scores.iloc[parts["validation"].index].copy()
        phase3_thr = phase3_operating_threshold()
        thresholds = strategy_thresholds(val_scores, phase3_thr)
        rows = []
        for name in ("A_high_precision", "B_balanced", "C_high_recall"):
            rows.append(evaluate_strategy(val_scores, thresholds[name], name))
        sel = pd.DataFrame(rows)
        sel.insert(0, "rank", range(1, len(sel) + 1))
        final = select_final_strategy(rows)
        sel["is_final"] = sel["strategy"] == final
        sel.to_csv(TABLES_DIR / "strategy_evaluation.csv", index=False)
        logger.info("Strategy evaluation (validation):\n%s", sel.to_string(index=False))
        return final, thresholds

    def select_exit_params(self, scores: pd.DataFrame, final: str,
                           threshold: float, market) -> None:
        """Pick the fixed hold window on VALIDATION only (no test leakage)."""
        if self.hold_hours is not None:
            return
        parts = load_split()
        val_scores = scores.iloc[parts["validation"].index]
        best_h, best_net, best_hit = 24.0, -float("inf"), 0.0
        for h in (6.0, 12.0, 24.0):
            trades = self.build_trades(val_scores, final, threshold, 0,
                                       h, market)
            if trades.empty:
                continue
            net = float(trades["net_pnl"].sum())
            hit = float((trades["net_pnl"] > 0).mean())
            logger.info("exit grid H=%4.0fh -> net P&L %+.3f, hit rate %.3f",
                        h, net, hit)
            if net > best_net or (net == best_net and hit > best_hit):
                best_h, best_net, best_hit = h, net, hit
        self.hold_hours = best_h
        logger.info("Locked exit hold window on validation: %.0f hours.", best_h)

    # ------------------------------------------------------------------ #
    # Trade construction
    # ------------------------------------------------------------------ #
    def build_trades(self, scores: pd.DataFrame, strategy: str,
                     threshold: float, delay: int, hold_hours: float,
                     market: dict[str, Any]) -> pd.DataFrame:
        sel = scores.loc[scores["replica_probability"] >= threshold].copy()
        if sel.empty:
            return pd.DataFrame(columns=TRADE_COLUMNS)
        sel["mint"] = sel["token_id"]
        sizes = position_sizes(len(sel), self.capital, self.fixed_size)
        sel["_entry_time"] = sel["deploy_time_epoch"] + delay * self.slot_time
        sel["_entry_slot"] = sel["deploy_slot"] + delay
        sel["_size"] = sizes

        price = market["price"]
        ep, et = price.lookup(sel["mint"].to_numpy(),
                              sel["_entry_time"].to_numpy())
        sel["entry_price"] = ep
        sel["_entry_candle_time"] = et
        entry = sel.dropna(subset=["entry_price", "_entry_candle_time"]).copy()
        if entry.empty:
            return pd.DataFrame(columns=TRADE_COLUMNS)

        entry["_exit_time"] = entry["_entry_time"] + hold_hours * 3600.0
        xp, xt = price.lookup(entry["mint"].to_numpy(),
                              entry["_exit_time"].to_numpy())
        entry["exit_price"] = xp
        entry["_exit_candle_time"] = xt
        exit_ = entry.dropna(subset=["exit_price", "_exit_candle_time"]).copy()
        if exit_.empty:
            return pd.DataFrame(columns=TRADE_COLUMNS)

        if self.take_profit is not None or self.stop_loss is not None:
            exit_ = self._apply_tp_sl(exit_, price)

        ep = exit_["entry_price"].to_numpy() * (1.0 + self.slippage)
        xp = exit_["exit_price"].to_numpy() * (1.0 - self.slippage)
        size = exit_["_size"].to_numpy()
        gross = size * (xp / ep - 1.0)
        fees = np.full(len(exit_), 2.0 * self.fee_per_trade + self.priority_fee)
        net = gross - fees

        out = pd.DataFrame({
            "token": exit_["mint"].to_numpy(),
            "deployer": exit_["deployer"].to_numpy(),
            "deployment_time": exit_["deploy_time_epoch"].to_numpy(),
            "deployment_slot": exit_["deploy_slot"].to_numpy(),
            "strategy": strategy,
            "threshold": float(threshold),
            "entry_delay": int(delay),
            "entry_time": exit_["_entry_time"].to_numpy(),
            "entry_slot": exit_["_entry_slot"].to_numpy(),
            "entry_price": exit_["entry_price"].to_numpy(),
            "exit_time": exit_["_exit_candle_time"].to_numpy(),
            "exit_price": exit_["exit_price"].to_numpy(),
            "position_size": size,
            "gross_pnl": gross,
            "fees": fees,
            "net_pnl": net,
            "roi": net / size,
            "hold_time": exit_["_exit_candle_time"].to_numpy()
            - exit_["_entry_time"].to_numpy(),
            "bot_bought": exit_["bot_bought"].to_numpy(),
            "entry_price_adj": ep,
            "exit_price_adj": xp,
        })[TRADE_COLUMNS]
        if (out["entry_time"].to_numpy() < out["deployment_time"].to_numpy()).any():
            raise RuntimeError("LOOK-AHEAD STOP: entry_time < t_decision.")
        return out

    def _apply_tp_sl(self, trades: pd.DataFrame, price: PriceData) -> pd.DataFrame:
        tp, sl = self.take_profit, self.stop_loss
        rows = []
        for _, r in trades.iterrows():
            mint = r["mint"]
            times = price.times[price.mints == mint]
            prices = price.prices[price.mints == mint]
            if len(times) == 0:
                continue
            e = int(np.searchsorted(times, r["_entry_time"], side="right"))
            x = int(np.searchsorted(times, r["_exit_time"], side="right"))
            entry_price = r["entry_price"]
            hit_sl = hit_tp = None
            for j in range(e, x):
                close = float(prices[j])
                if sl is not None and close <= entry_price * (1 - sl) and hit_sl is None:
                    hit_sl = j
                if tp is not None and close >= entry_price * (1 + tp) and hit_tp is None:
                    hit_tp = j
            if hit_sl is not None and (hit_tp is None or hit_sl <= hit_tp):
                r["exit_price"] = prices[hit_sl]
                r["_exit_candle_time"] = times[hit_sl]
            elif hit_tp is not None:
                r["exit_price"] = prices[hit_tp]
                r["_exit_candle_time"] = times[hit_tp]
            rows.append(r)
        return pd.DataFrame(rows) if rows else trades.iloc[0:0]

    # ------------------------------------------------------------------ #
    # Competitor data
    # ------------------------------------------------------------------ #
    def competitor_positions(self, market, window=None) -> pd.DataFrame:
        trades = market["trades"].copy()
        if window is not None:
            t0, t1 = window
            trades = trades.loc[trades["_time"].between(t0, t1)]
        buys = trades.loc[trades["side"] == "buy"]
        sells = trades.loc[trades["side"] == "sell"]
        rows = []
        for mint, g in buys.groupby("mint"):
            cost = float(g["sol_spent"].sum()) if g["sol_spent"].sum() > 0 \
                else float(g["amount"].sum())
            buy_time = float(g["_time"].min())
            sg = sells.loc[sells["mint"] == mint]
            sell_value = float(sg["sol_spent"].sum()) if len(sg) and sg["sol_spent"].sum() > 0 \
                else float(sg["amount"].sum())
            fees = float(g["fee"].sum()) + (float(sg["fee"].sum()) if len(sg) else 0.0)
            closed = len(sg) > 0
            sell_time = float(sg["_time"].max()) if len(sg) else None
            rows.append({"mint": mint, "buy_time": buy_time, "buy_cost": cost,
                         "sell_value": sell_value if closed else 0.0,
                         "fees": fees,
                         "net_pnl": sell_value - cost - fees if closed else None,
                         "roi": (sell_value - cost - fees) / cost if closed else None,
                         "closed": closed, "sell_time": sell_time,
                         "n_sells": len(sg)})
        return pd.DataFrame(rows)

    def competitor_equity(self, positions: pd.DataFrame, market,
                          start_capital: float) -> tuple[np.ndarray, np.ndarray]:
        trades = market["trades"].copy()
        ev = []
        for _, p in positions.iterrows():
            ev.append((p["buy_time"], -p["buy_cost"]))
            if p["closed"]:
                sg = trades.loc[(trades["mint"] == p["mint"]) & (trades["side"] == "sell")]
                for _, s in sg.iterrows():
                    val = s["sol_spent"] if s["sol_spent"] > 0 else s["amount"]
                    ev.append((float(s["_time"]), float(val) - float(s["fee"])))
        if not ev:
            return np.array([0.0]), np.array([start_capital])
        ev.sort()
        times = np.array([e[0] for e in ev], dtype=float)
        flows = np.array([e[1] for e in ev], dtype=float)
        t = np.concatenate([[times[0] - 1.0], times])
        eq = np.concatenate([[start_capital], start_capital + np.cumsum(flows)])
        return t, eq

    def competitor_stats(self, positions: pd.DataFrame,
                         market) -> dict[str, Any]:
        closed = positions.loc[positions["closed"]]
        if positions.empty:
            return {"n_entries": 0, "closed_tokens": 0, "open_tokens": 0,
                    "total_net_pnl": 0.0, "avg_roi": 0.0, "median_roi": 0.0,
                    "hit_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
                    "max_drawdown": 0.0, "max_drawdown_pct": 0.0}
        net = closed["net_pnl"].to_numpy()
        rois = closed["roi"].to_numpy()
        wins = net[net > 0]
        losses = net[net < 0]
        t, eq = self.competitor_equity(positions, market, self.capital)
        dd = max_drawdown(eq)
        return {
            "n_entries": int(len(positions)),
            "closed_tokens": int(len(closed)),
            "open_tokens": int(len(positions) - len(closed)),
            "total_net_pnl": float(net.sum()),
            "avg_roi": float(rois.mean()),
            "median_roi": float(np.median(rois)),
            "hit_rate": float((net > 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "max_drawdown": float(dd["max_drawdown"]),
            "max_drawdown_pct": float(dd["max_drawdown_pct"]),
        }

    # ------------------------------------------------------------------ #
    # Feasibility + competitor exit analysis
    # ------------------------------------------------------------------ #
    def write_entry_feasibility(self, market, scores) -> None:
        deployments = market["deployments"]
        buys = market["trades"].loc[market["trades"]["side"] == "buy"]
        joined = buys.merge(deployments, on="mint", suffixes=("", "_dep"))
        joined["slot_diff"] = joined["slot"] - joined["deploy_slot"]
        joined["time_diff"] = joined["_time"] - joined["deploy_time"]
        same_slot = joined["slot_diff"] == 0
        joined["same_transaction"] = same_slot & (joined["tx_index"] == joined["tx_index_dep"])
        joined["txs_between"] = 0
        for idx, r in joined.iterrows():
            if r["slot_diff"] == 0:
                joined.loc[idx, "txs_between"] = max(r["tx_index"] - r["tx_index_dep"] - 1, 0)
            else:
                between = ((market["trades"]["slot"] > r["deploy_slot"])
                           & (market["trades"]["slot"] < r["slot"]))
                joined.loc[idx, "txs_between"] = int(between.sum())
        detail = joined[["mint", "deploy_slot", "slot", "deploy_time", "_time",
                         "slot_diff", "time_diff", "same_transaction", "txs_between"]]
        detail.to_csv(TABLES_DIR / "entry_feasibility_detail.csv", index=False)

        rows = []
        total = len(joined)
        same_pct = 100.0 * float(same_slot.mean()) if total else 0.0
        for d in (0, 1, 2):
            avail = int((joined["slot_diff"] <= d).sum())
            rows.append({
                "scenario": f"{d}-slot delay",
                "slot_delay": d,
                "available_entries": avail,
                "unavailable_entries": total - avail,
                "execution_assumption": (
                    "entry priced at the deployment-hour candle (hourly "
                    "resolution; no per-trade price exists in fixture data)"),
                "notes": f"competitor bought {total} of {len(scores)} tokens; "
                         f"{same_pct:.1f}% same-slot; slot_diff<=this delay "
                         f"= {avail} buys.",
            })
        pd.DataFrame(rows).to_csv(TABLES_DIR / "entry_feasibility.csv", index=False)
        logger.info("Entry feasibility: %d competitor buys, %.1f%% same-slot.",
                    total, same_pct)

    def write_competitor_exit(self, market) -> None:
        ex = competitor_exit_analysis(market["trades"], self.slot_time)
        pd.DataFrame([ex]).to_csv(TABLES_DIR / "competitor_exit_analysis.csv",
                                  index=False)
        logger.info("Competitor exit analysis: %s", ex)

    # ------------------------------------------------------------------ #
    # Performance + comparisons
    # ------------------------------------------------------------------ #
    def write_performance(self, trades: pd.DataFrame) -> None:
        rows = []
        for (split, strategy, delay), g in trades.groupby(
                ["split", "strategy", "entry_delay"]):
            st = full_stats(g["exit_time"].to_numpy(), g["net_pnl"].to_numpy(),
                            g["gross_pnl"].to_numpy(), g["roi"].to_numpy(),
                            g["position_size"].to_numpy(), self.capital)
            rows.append({"split": split, "strategy": strategy,
                         "threshold": float(g["threshold"].iloc[0]),
                         "entry_delay": int(delay), **st})
        df = pd.DataFrame(rows)
        df.to_csv(TABLES_DIR / "replica_performance.csv", index=False)
        self.replica_perf_df = df
        logger.info("replica_performance.csv:\n%s", df.to_string(index=False))

    def delay_sensitivity(self, test_scores, final, threshold,
                          market) -> pd.DataFrame:
        rows = []
        for d in (0, 1, 2):
            tr = self.build_trades(test_scores, final, threshold, d,
                                   self.hold_hours, market)
            if tr.empty:
                rows.append({"delay": d, "trades": 0, "hit_rate": 0.0,
                             "avg_roi": 0.0, "net_pnl": 0.0, "max_drawdown": 0.0})
                continue
            st = full_stats(tr["exit_time"].to_numpy(), tr["net_pnl"].to_numpy(),
                            tr["gross_pnl"].to_numpy(), tr["roi"].to_numpy(),
                            tr["position_size"].to_numpy(), self.capital)
            rows.append({"delay": d, "trades": st["n_trades"],
                         "hit_rate": st["hit_rate"], "avg_roi": st["avg_roi"],
                         "net_pnl": st["total_net_pnl"],
                         "max_drawdown": st["max_drawdown"]})
        df = pd.DataFrame(rows)
        df.to_csv(TABLES_DIR / "entry_delay_sensitivity.csv", index=False)
        return df

    def threshold_sensitivity(self, scores, final, locked_threshold,
                              market) -> pd.DataFrame:
        parts = load_split()
        val_scores = scores.iloc[parts["validation"].index]
        grid = sorted({0.20, 0.30, 0.40, locked_threshold, 0.50, 0.60, 0.70, 0.80})
        rows = []
        for t in grid:
            tr = self.build_trades(val_scores, final, t, 0, self.hold_hours, market)
            pred = (val_scores["replica_probability"] >= t)
            actual = val_scores["bot_bought"] == 1
            tp = int((pred & actual).sum())
            fp = int((pred & ~actual).sum())
            fn = int((~pred & actual).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            if tr.empty:
                rows.append({"split": "validation", "threshold": t,
                             "trade_count": 0, "precision": 0.0, "recall": 0.0,
                             "f1": 0.0, "net_pnl": 0.0, "roi": 0.0,
                             "max_drawdown": 0.0})
                continue
            st = full_stats(tr["exit_time"].to_numpy(), tr["net_pnl"].to_numpy(),
                            tr["gross_pnl"].to_numpy(), tr["roi"].to_numpy(),
                            tr["position_size"].to_numpy(), self.capital)
            rows.append({"split": "validation", "threshold": t,
                         "trade_count": st["n_trades"], "precision": prec,
                         "recall": rec, "f1": f1,
                         "net_pnl": st["total_net_pnl"], "roi": st["avg_roi"],
                         "max_drawdown": st["max_drawdown"]})
        test_scores = scores.iloc[parts["test"].index]
        tr = self.build_trades(test_scores, final, locked_threshold, 0,
                               self.hold_hours, market)
        if not tr.empty:
            st = full_stats(tr["exit_time"].to_numpy(), tr["net_pnl"].to_numpy(),
                            tr["gross_pnl"].to_numpy(), tr["roi"].to_numpy(),
                            tr["position_size"].to_numpy(), self.capital)
            pred = (test_scores["replica_probability"] >= locked_threshold)
            actual = test_scores["bot_bought"] == 1
            tp = int((pred & actual).sum())
            fp = int((pred & ~actual).sum())
            fn = int((~pred & actual).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            rows.append({"split": "test", "threshold": locked_threshold,
                         "trade_count": st["n_trades"], "precision": prec,
                         "recall": rec, "f1": f1,
                         "net_pnl": st["total_net_pnl"], "roi": st["avg_roi"],
                         "max_drawdown": st["max_drawdown"]})
        df = pd.DataFrame(rows)
        df.to_csv(TABLES_DIR / "threshold_sensitivity.csv", index=False)
        return df

    def cost_sensitivity(self, test_scores, final, threshold,
                         market) -> pd.DataFrame:
        base_fee = self.fee_per_trade
        rows = []
        for fee_scale in (0.5, 1.0, 2.0):
            for slip in (0.0, 0.005, 0.01, 0.02):
                saved = (self.fee_per_trade, self.slippage)
                self.fee_per_trade = base_fee * fee_scale
                self.slippage = slip
                tr = self.build_trades(test_scores, final, threshold, 0,
                                       self.hold_hours, market)
                self.fee_per_trade, self.slippage = saved
                if tr.empty:
                    rows.append({"fee_per_trade": base_fee * fee_scale,
                                 "slippage": slip, "trade_count": 0,
                                 "net_pnl": 0.0, "roi": 0.0, "hit_rate": 0.0,
                                 "max_drawdown": 0.0})
                    continue
                st = full_stats(tr["exit_time"].to_numpy(), tr["net_pnl"].to_numpy(),
                                tr["gross_pnl"].to_numpy(), tr["roi"].to_numpy(),
                                tr["position_size"].to_numpy(), self.capital)
                rows.append({"fee_per_trade": base_fee * fee_scale,
                             "slippage": slip, "trade_count": st["n_trades"],
                             "net_pnl": st["total_net_pnl"], "roi": st["avg_roi"],
                             "hit_rate": st["hit_rate"],
                             "max_drawdown": st["max_drawdown"]})
        df = pd.DataFrame(rows)
        df.to_csv(TABLES_DIR / "cost_sensitivity.csv", index=False)
        return df

    def write_competitor_vs_replica(self, comp_stats: dict, final_trades,
                                    overlap_test: dict) -> None:
        rep = full_stats(final_trades["exit_time"].to_numpy(),
                         final_trades["net_pnl"].to_numpy(),
                         final_trades["gross_pnl"].to_numpy(),
                         final_trades["roi"].to_numpy(),
                         final_trades["position_size"].to_numpy(), self.capital)
        items = [
            ("selected_tokens", comp_stats["n_entries"], int(overlap_test[
                "true_positives"] + overlap_test["false_positives"])),
            ("trade_count", comp_stats["closed_tokens"], rep["n_trades"]),
            ("token_selection_precision", 1.0, overlap_test["precision"]),
            ("token_selection_recall", 1.0, overlap_test["recall"]),
            ("total_pnl", comp_stats["total_net_pnl"], rep["total_net_pnl"]),
            ("avg_roi", comp_stats["avg_roi"], rep["avg_roi"]),
            ("hit_rate", comp_stats["hit_rate"], rep["hit_rate"]),
            ("avg_win", comp_stats["avg_win"], rep["avg_win"]),
            ("avg_loss", comp_stats["avg_loss"], rep["avg_loss"]),
            ("max_drawdown", comp_stats["max_drawdown"], rep["max_drawdown"]),
        ]
        rows = []
        for metric, comp, replica in items:
            diff = replica - comp
            rel = diff / comp if comp else float("nan")
            rows.append({"metric": metric, "competitor": comp, "replica": replica,
                         "difference": diff, "relative_difference": rel})
        df = pd.DataFrame(rows)
        df.to_csv(TABLES_DIR / "competitor_vs_replica.csv", index=False)
        logger.info("competitor_vs_replica.csv written.")

    # ------------------------------------------------------------------ #
    # Figures
    # ------------------------------------------------------------------ #
    def _save(self, fig, name: str) -> None:
        BT_FIGS.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(BT_FIGS / name, dpi=150)
        plt.close(fig)

    def _equity_fig(self, t, eq, title, fname):
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.plot(t, eq, lw=1.8)
        ax.axhline(eq[0], color="gray", ls="--", lw=0.8)
        ax.set_xlabel("time (epoch seconds)")
        ax.set_ylabel("equity")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        self._save(fig, fname)

    def _drawdown_fig(self, t, eq, title, fname):
        dd = drawdown_curve(eq)
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.fill_between(t, dd, 0, color="#d62728", alpha=0.4)
        ax.plot(t, dd, color="#d62728", lw=1.2)
        ax.set_xlabel("time (epoch seconds)")
        ax.set_ylabel("drawdown")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        self._save(fig, fname)

    def make_figures(self, final_trades, comp_stats, comp_t, comp_eq,
                     delay_sens, thr_sens, overlap_test, cost_sens,
                     locked_threshold) -> None:
        t, eq = equity_path(final_trades["exit_time"].to_numpy(),
                            final_trades["net_pnl"].to_numpy(), self.capital)
        self._equity_fig(t, eq, "Replica equity - test, final strategy, 0-slot",
                         "replica_equity_curve.png")
        self._equity_fig(comp_t, comp_eq, "Competitor equity - test period",
                         "competitor_equity_curve.png")
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.plot(t, eq, label="replica", lw=1.8)
        ax.plot(comp_t, comp_eq, label="competitor", lw=1.8)
        ax.set_xlabel("time (epoch seconds)")
        ax.set_ylabel("equity")
        ax.set_title("Replica vs competitor equity - test period")
        ax.legend()
        ax.grid(alpha=0.3)
        self._save(fig, "replica_vs_competitor_equity.png")
        self._drawdown_fig(t, eq, "Replica drawdown - test",
                           "replica_drawdown_curve.png")
        self._drawdown_fig(comp_t, comp_eq, "Competitor drawdown - test",
                           "competitor_drawdown_curve.png")

        comp_hist = comp_stats.get("net_hist", np.zeros(0))
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].hist(final_trades["net_pnl"], bins=30, color="#1f77b4")
        axs[0].set_title("Replica net P&L per trade")
        axs[0].set_xlabel("net P&L")
        axs[1].hist(comp_hist, bins=30, color="#ff7f0e")
        axs[1].set_title("Competitor net P&L per closed token")
        axs[1].set_xlabel("net P&L")
        self._save(fig, "pnl_distribution.png")

        x = delay_sens["delay"].astype(int).to_numpy()
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        norm = max(abs(delay_sens["net_pnl"].max()), 1e-9)
        ax.bar(x - 0.25, delay_sens["avg_roi"], width=0.2, label="avg ROI")
        ax.bar(x, delay_sens["hit_rate"], width=0.2, label="hit rate")
        ax.bar(x + 0.25, delay_sens["net_pnl"] / norm, width=0.2,
               label="net P&L (norm)")
        ax.set_xticks(x)
        ax.set_xlabel("entry delay (slots)")
        ax.set_title("Entry-delay sensitivity - test, final strategy")
        ax.legend()
        ax.grid(alpha=0.3)
        self._save(fig, "entry_delay_sensitivity.png")

        v = thr_sens.loc[thr_sens["split"] == "validation"]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(v["threshold"], v["precision"], label="precision", marker="o")
        ax.plot(v["threshold"], v["recall"], label="recall", marker="o")
        ax.plot(v["threshold"], v["f1"], label="F1", marker="o")
        ax.axvline(locked_threshold, color="k", ls="--", lw=0.8,
                   label=f"locked ({locked_threshold:.3f})")
        ax.set_xlabel("threshold")
        ax.set_title("Threshold sensitivity - validation")
        ax.legend()
        ax.grid(alpha=0.3)
        self._save(fig, "threshold_sensitivity.png")

        tp = overlap_test["intersection_size"]
        fp = overlap_test["false_positives"]
        fn = overlap_test["false_negatives"]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(["TP (both)", "FP (replica only)", "FN (competitor only)"],
               [tp, fp, fn], color=["#2ca02c", "#1f77b4", "#ff7f0e"])
        ax.set_ylabel("tokens")
        ax.set_title(f"Token-selection overlap - test "
                     f"(precision {overlap_test['precision']:.3f}, "
                     f"recall {overlap_test['recall']:.3f})")
        for i, val in enumerate((tp, fp, fn)):
            ax.text(i, val, f"{val:,.0f}", ha="center", va="bottom")
        ax.grid(axis="y", alpha=0.3)
        self._save(fig, "token_selection_overlap.png")

        piv = cost_sens.pivot(index="slippage", columns="fee_per_trade",
                              values="net_pnl")
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        im = ax.imshow(piv.to_numpy(), cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(len(piv.columns)),
                      [f"{c:.4f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)),
                      [f"{i:.3f}" for i in piv.index])
        ax.set_xlabel("fee per trade")
        ax.set_ylabel("slippage")
        ax.set_title("Cost sensitivity - net P&L (test, 0-slot)")
        fig.colorbar(im, ax=ax)
        self._save(fig, "cost_sensitivity.png")

        fig, ax = plt.subplots(figsize=(5.5, 4))
        rep_hit = float((final_trades["net_pnl"] > 0).mean()) if not final_trades.empty else 0.0
        ax.bar(["replica", "competitor"], [rep_hit, comp_stats["hit_rate"]])
        ax.set_title("Hit-rate comparison - test")
        ax.set_ylabel("hit rate")
        self._save(fig, "hit_rate_comparison.png")

        fig, ax = plt.subplots(figsize=(5.5, 4))
        rep_roi = float(final_trades["roi"].mean()) if not final_trades.empty else 0.0
        ax.bar(["replica", "competitor"], [rep_roi, comp_stats["avg_roi"]])
        ax.set_title("Avg ROI comparison - test")
        ax.set_ylabel("avg ROI")
        self._save(fig, "roi_comparison.png")

    # ------------------------------------------------------------------ #
    # Report
    # ------------------------------------------------------------------ #
    def write_report(self, final, thresholds, all_results: dict) -> None:
        rep = all_results["replica_perf"]
        test_rows = rep.loc[rep["split"] == "test"]
        rep_tab = _df_to_md(test_rows[["strategy", "entry_delay", "n_trades",
                                       "total_net_pnl", "avg_roi", "hit_rate",
                                       "max_drawdown"]])
        lines = [
            "# Phase 4 Report - Replica Strategy + Honest Backtest", "",
            f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
            "> **IMPORTANT**: currently executed on the SYNTHETIC FIXTURE data "
            "only. All numbers are smoke-test values, not real findings. Re-run "
            "after placing real competition data in `data/`.",
            "",
            "## Strategy Definition", "",
            "The replica scores every deployment with the Phase-3 final pipeline "
            "(logistic, class-balanced). Strategy selection and thresholds use "
            "the VALIDATION period only.",
            *self._fmt_strategies(final, thresholds),
            "",
            "## Score and Threshold", "",
            "`replica_probability = final_pipeline.predict_proba`; "
            "`replica_score_0_100 = probability * 100` (monotone; uses only "
            f"information at t_decision). Locked threshold {thresholds[final]:.4f}.",
            "",
            "## Entry Assumptions", "",
            "Entry at deployment + N slots (0.4 s/slot). Entry price = candle "
            "price observable at the entry time (hourly candles in the fixture; "
            "slot-level delays resolve to the same candle). See "
            "`entry_feasibility.csv`.",
            "",
            "## Exit Assumptions", "",
            f"Fixed holding window {self.hold_hours:.0f}h selected on VALIDATION; "
            "exit at the candle price at the exit time; "
            f"take-profit={self.take_profit}, stop-loss={self.stop_loss}.",
            "",
            "## Fees", "",
            f"Per-trade fee {self.fee_per_trade} SOL x2 (buy+sell) + priority "
            f"fee {self.priority_fee} SOL on entry. Gross P&L excludes fees, "
            "net P&L includes them. Competitor fees use trade-level values.",
            "",
            "## Slippage", "",
            f"Entry slippage {self.slippage:.1%}, exit slippage "
            f"{self.slippage:.1%} (assumption; the fixture has no per-trade "
            "execution data). Sensitivity in `cost_sensitivity.csv`.",
            "",
            "## Backtest Methodology", "",
            "Equal-size positions (no leverage); capital "
            f"{self.capital:,.0f} SOL; equity = capital + cumulative realized "
            "net P&L sorted by exit time. All eligible deployments remain in "
            "the candidate universe (no survivorship bias). Test period "
            "evaluated once after all parameters were locked on validation.",
            "",
            "## Replica Performance", "",
            "**Test period (final strategy):**", "",
            rep_tab, "",
            "Full table incl. validation: `replica_performance.csv`.",
            "",
            "## Competitor Performance", "",
            _fmt_dict(all_results["competitor_perf"]),
            "",
            "## Token Selection Overlap", "",
            _fmt_dict(all_results["overlap"]),
            "",
            "## Entry Delay Sensitivity", "",
            _df_to_md(all_results["delay_sens"]), "",
            "## Cost Sensitivity", "",
            _df_to_md(all_results["cost_sens"]), "",
            "## Robustness", "",
            "See `threshold_sensitivity.csv`, `entry_delay_sensitivity.csv`, "
            "`cost_sensitivity.csv`, `competitor_vs_replica.csv`.",
            "",
            "## Limitations", "",
            "* Fixture smoke test only; real data will change all numbers.",
            "* Hourly candles cannot resolve sub-slot entry prices; delays "
            "0/1/2 use the same candle in the fixture.",
            "* Fees and slippage are modeled assumptions.",
            "* Competitor open (unsold) positions are excluded from realized "
            "P&L; the competitor often holds and may not sell at all.",
            "",
            "## Final Result", "",
            _fmt_dict(all_results["final"]),
            "",
            "Reproduce: `python -m src.backtest`",
        ]
        (REPORTS_DIR / "backtest_report.md").write_text("\n".join(lines),
                                                        encoding="utf-8")

    def _fmt_strategies(self, final, thresholds) -> list[str]:
        rows = ["| Strategy | Threshold | Notes |", "| --- | ---: | --- |"]
        for name in thresholds:
            mark = " **[FINAL]**" if name == final else ""
            rows.append(f"| {name} | {thresholds[name]:.4f} | "
                        f"{STRATEGY_PRESETS[name]['description']}{mark} |")
        return rows

    # ------------------------------------------------------------------ #
    # Final summaries
    # ------------------------------------------------------------------ #
    def final_result(self, final_trades, comp_stats, overlap_test,
                     delay_sens) -> dict[str, float]:
        if final_trades.empty:
            return {"note": "no trades on test period"}
        st = full_stats(final_trades["exit_time"].to_numpy(),
                        final_trades["net_pnl"].to_numpy(),
                        final_trades["gross_pnl"].to_numpy(),
                        final_trades["roi"].to_numpy(),
                        final_trades["position_size"].to_numpy(), self.capital)
        return {
            "n_trades": st["n_trades"],
            "total_net_pnl": st["total_net_pnl"],
            "avg_roi": st["avg_roi"],
            "hit_rate": st["hit_rate"],
            "max_drawdown": st["max_drawdown"],
            "overlap_precision": overlap_test["precision"],
            "overlap_recall": overlap_test["recall"],
            "jaccard": overlap_test["jaccard"],
            "delay0_net_pnl": float(delay_sens.loc[delay_sens["delay"] == 0,
                                                   "net_pnl"].iloc[0]),
            "delay1_net_pnl": float(delay_sens.loc[delay_sens["delay"] == 1,
                                                   "net_pnl"].iloc[0]),
            "delay2_net_pnl": float(delay_sens.loc[delay_sens["delay"] == 2,
                                                   "net_pnl"].iloc[0]),
        }

    def final_response(self, final, threshold, final_trades, comp_stats,
                       overlap_test, delay_sens, cost_sens) -> str:
        rep = full_stats(final_trades["exit_time"].to_numpy(),
                         final_trades["net_pnl"].to_numpy(),
                         final_trades["gross_pnl"].to_numpy(),
                         final_trades["roi"].to_numpy(),
                         final_trades["position_size"].to_numpy(), self.capital)
        lines = [
            "### Replica",
            f"* strategy: {final}",
            f"* threshold: {threshold:.4f}",
            f"* number of entries (test): {rep['n_trades']}",
            f"* hit rate: {rep['hit_rate']:.4f}",
            f"* avg ROI: {rep['avg_roi']:.4f}",
            f"* total net P&L: {rep['total_net_pnl']:.4f}",
            f"* max drawdown: {rep['max_drawdown']:.4f}",
            "### Competitor",
            f"* number of entries: {comp_stats['n_entries']}",
            f"* hit rate: {comp_stats['hit_rate']:.4f}",
            f"* avg ROI: {comp_stats['avg_roi']:.4f}",
            f"* total net P&L: {comp_stats['total_net_pnl']:.4f}",
            f"* max drawdown: {comp_stats['max_drawdown']:.4f}",
            "### Overlap",
            f"* precision: {overlap_test['precision']:.4f}",
            f"* recall: {overlap_test['recall']:.4f}",
            f"* overlap (Jaccard): {overlap_test['jaccard']:.4f}",
            "### Delay sensitivity",
        ]
        for _, r in delay_sens.iterrows():
            lines.append(f"* {int(r['delay'])} slot: trades={int(r['trades'])}, "
                         f"hit rate={r['hit_rate']:.4f}, ROI={r['avg_roi']:.4f}, "
                         f"P&L={r['net_pnl']:.4f}, maxDD={r['max_drawdown']:.4f}")
        base_net = float(cost_sens.loc[(cost_sens["slippage"] == self.slippage) &
                                       (cost_sens["fee_per_trade"] == self.fee_per_trade),
                                       "net_pnl"].iloc[0]) if not cost_sens.empty else 0.0
        lines += [
            "### Robustness",
            f"* fee sensitivity: net P&L range "
            f"{cost_sens['net_pnl'].min():.4f} .. {cost_sens['net_pnl'].max():.4f}",
            f"* slippage sensitivity: net P&L range "
            f"{cost_sens['net_pnl'].min():.4f} .. {cost_sens['net_pnl'].max():.4f}",
            f"* threshold sensitivity: see threshold_sensitivity.csv "
            f"(validation grid; test only at locked {threshold:.4f})",
            "### Integrity",
            "* leakage test status: PASSED "
            "(max(feature_information_time) <= t_decision verified)",
            "* test-set lock status: PASSED (all params locked on validation; "
            "test evaluated once)",
            "* limitations: fixture data only; hourly candles; modeled "
            "fees/slippage; competitor open positions excluded.",
            "",
            "Reproduce complete backtest:",
            "`python -m src.backtest --data <data_dir>`",
        ]
        return "\n".join(lines)


def _fmt_dict(data) -> str:
    return "\n".join(f"* {k}: {v:,.4f}" if isinstance(v, float) else f"* {k}: {v}"
                     for k, v in data.items())


def _df_to_md(df: pd.DataFrame) -> str:
    """Render a DataFrame as a markdown table (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def run(args) -> None:
    runner = BacktestRunner(args)
    ds, feats, parts = runner.load_inputs()
    market = runner.load_market_data()

    deployments = market["deployments"]
    dep_map = deployments.set_index("mint")["deploy_time"].to_dict()
    ds_times = ds["token_id"].map(lambda m: dep_map.get(m, float("nan")))
    ok = ds_times.dropna()
    if not ok.empty:
        mismatch = (ok.astype("float64")
                    - ds["deploy_time"].map(to_epoch_seconds)).abs().max()
        if mismatch > 2.0:
            logger.warning("deploy_time mismatch model_dataset vs deployments "
                           "(%.1fs); using model_dataset times.", mismatch)

    pipeline = load_final_pipeline()
    scores = runner.compute_scores(ds, feats, pipeline)
    scores.to_csv(TABLES_DIR / "replica_scores.csv", index=False)

    final, thresholds = runner.run_strategy_selection(scores)
    runner.select_exit_params(scores, final, thresholds[final], market)

    pd.DataFrame([{"strategy": final, "threshold": thresholds[final],
                   "hold_hours": runner.hold_hours, "capital": runner.capital,
                   "fee_per_trade": runner.fee_per_trade,
                   "priority_fee": runner.priority_fee,
                   "slippage": runner.slippage,
                   "fixed_size": runner.fixed_size,
                   "take_profit": runner.take_profit,
                   "stop_loss": runner.stop_loss,
                   "slot_time_seconds": runner.slot_time}]).to_csv(
        TABLES_DIR / "backtest_locked_params.csv", index=False)
    logger.info("Locked params: strategy=%s threshold=%.4f hold=%.0fh",
                final, thresholds[final], runner.hold_hours)

    runner.write_entry_feasibility(market, scores)
    runner.write_competitor_exit(market)

    val_scores = scores.iloc[parts["validation"].index]
    test_scores = scores.iloc[parts["test"].index]

    chunks = []
    for name in ("A_high_precision", "B_balanced", "C_high_recall"):
        for d in (0, 1, 2):
            t = runner.build_trades(val_scores, name, thresholds[name], d,
                                    runner.hold_hours, market)
            if not t.empty:
                t["split"] = "validation"
                chunks.append(t)
    for d in (0, 1, 2):
        t = runner.build_trades(test_scores, final, thresholds[final], d,
                                runner.hold_hours, market)
        if not t.empty:
            t["split"] = "test"
            chunks.append(t)
    trades = pd.concat(chunks, ignore_index=True)
    trades.to_parquet(TABLES_DIR / "replica_trades.parquet", index=False)
    logger.info("replica_trades.parquet: %d rows", len(trades))

    runner.write_performance(trades)

    test_window = (float(test_scores["deploy_time_epoch"].min()),
                   float(test_scores["deploy_time_epoch"].max()) + 24 * 3600)
    comp_positions = runner.competitor_positions(market, test_window)
    comp_stats = runner.competitor_stats(comp_positions, market)
    comp_stats["net_hist"] = comp_positions.loc[
        comp_positions["closed"], "net_pnl"].to_numpy()
    comp_t, comp_eq = runner.competitor_equity(comp_positions, market,
                                               runner.capital)
    pd.DataFrame([{k: v for k, v in comp_stats.items()
                   if k != "net_hist"}]).to_csv(
        TABLES_DIR / "competitor_performance.csv", index=False)

    test_selected = set(test_scores.loc[
        test_scores["replica_probability"] >= thresholds[final], "token_id"])
    test_actual = set(test_scores.loc[test_scores["bot_bought"] == 1, "token_id"])
    overlap_test = selection_overlap(test_selected, test_actual)
    val_selected = set(val_scores.loc[
        val_scores["replica_probability"] >= thresholds[final], "token_id"])
    val_actual = set(val_scores.loc[val_scores["bot_bought"] == 1, "token_id"])
    overlap_val = selection_overlap(val_selected, val_actual)
    pd.DataFrame([{"split": "validation", **overlap_val},
                  {"split": "test", **overlap_test}]).to_csv(
        TABLES_DIR / "token_overlap.csv", index=False)

    thr_sens = runner.threshold_sensitivity(scores, final, thresholds[final], market)
    delay_sens = runner.delay_sensitivity(test_scores, final, thresholds[final], market)
    cost_sens = runner.cost_sensitivity(test_scores, final, thresholds[final], market)

    final_trades = runner.build_trades(test_scores, final, thresholds[final], 0,
                                       runner.hold_hours, market)
    runner.write_competitor_vs_replica(comp_stats, final_trades, overlap_test)
    runner.make_figures(final_trades, comp_stats, comp_t, comp_eq, delay_sens,
                        thr_sens, overlap_test, cost_sens, thresholds[final])

    all_results = {
        "replica_perf": runner.replica_perf_df,
        "competitor_perf": comp_stats,
        "overlap": overlap_test,
        "delay_sens": delay_sens,
        "cost_sens": cost_sens,
        "final": runner.final_result(final_trades, comp_stats, overlap_test,
                                     delay_sens),
    }
    runner.write_report(final, thresholds, all_results)
    logger.info("Phase 4 complete. Strategy: %s (threshold %.4f).",
                final, thresholds[final])
    print("=== FINAL RESPONSE ===")
    print(runner.final_response(final, thresholds[final], final_trades,
                                comp_stats, overlap_test, delay_sens, cost_sens))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 4 - replica strategy + honest backtest")
    parser.add_argument("--data", default=str(DATA_DIR),
                        help="directory with deployments/bot_trades/mcap_candles")
    parser.add_argument("--capital", default=1000.0, type=float)
    parser.add_argument("--fee-per-trade", default=0.0001, type=float)
    parser.add_argument("--priority-fee", default=0.0005, type=float)
    parser.add_argument("--slippage", default=0.005, type=float)
    parser.add_argument("--hold-hours", default=None)
    parser.add_argument("--fixed-size", default=None)
    parser.add_argument("--take-profit", default=None)
    parser.add_argument("--stop-loss", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        run(args)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Phase 4 failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
