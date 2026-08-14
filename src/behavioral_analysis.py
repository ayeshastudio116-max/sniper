"""PHASE 1B - Full behavioral analysis of the target sniper bot (Part 1).

Quantifies the target wallet's behavior using ONLY its own on-chain records:

* entry behavior  (tokens bought, buy txs, entry-size distribution)
* entry latency   (deployment -> first buy in slots AND seconds; zero-block /
                   next-slot / later shares; in-block transaction position and
                   same-bundle inference)
* holding behavior (hold time, sells per token, partial vs full exit, burn usage)
* performance     (hit rate, win/loss, P&L distribution, equity, drawdown)

P&L is computed from the price/market-cap candle series at the buy and first-sell
timestamps when trade-level SOL proceeds are not available (the fixture's sell
rows carry ``sol_spent = 0``). The basis actually used is always reported in the
output table so the numbers are never presented as exact.

This module is behavioral / descriptive only. Nothing computed here is ever an
entry feature (Part 2/3 features are built strictly from data at ``t_decision``).

Outputs:
  outputs/tables/behavioral_statistics.csv   entry + latency + holding stats
  outputs/tables/latency_statistics.csv      latency table
  outputs/tables/pnl_statistics.csv          performance table
  outputs/tables/competitor_positions_pnl.csv per-token P&L detail
  outputs/figures/behavioral/*.png           8 publication-quality charts
  outputs/reports/behavioral_analysis.md     Part-1 report

Usage:
    python -m src.behavioral_analysis [--data DIR]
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

from src.config import DATA_DIR, FIGURES_DIR, REPORTS_DIR, TABLES_DIR, TARGET_WALLET
from src.data_loader import find_data_files, parquet_info, read_head, row_count
from src.feature_engineering import find_column
from src.metrics import equity_path, max_drawdown, trade_stats
from src.validation import coerce_datetime

logger = logging.getLogger("behavioral_analysis")

BEHAV_FIGS = FIGURES_DIR / "behavioral"

SIDE_MAP = {"buy": "buy", "sell": "sell", "b": "buy", "s": "sell", "in": "buy",
            "out": "sell", "1": "buy", "0": "sell", "swap_in": "buy",
            "swap_out": "sell", "deposit": "buy", "withdraw": "sell"}


# --------------------------------------------------------------------------- #
# Data loading (schema-flexible)
# --------------------------------------------------------------------------- #
def _find_file(data_dir: Path, *name_parts: str) -> Path | None:
    for p in find_data_files(data_dir):
        lowered = p.name.lower()
        if all(k in lowered for k in name_parts):
            return p
    return None


def _load_table(path: Path | None, expected: str) -> pd.DataFrame:
    if path is None:
        logger.warning("No %s dataset found; behavior analysis limited.", expected)
        return pd.DataFrame()
    return pd.read_parquet(path)


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
class BehavioralAnalyzer:
    """Compute and persist the Part-1 behavioral statistics and figures."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.dep: pd.DataFrame = pd.DataFrame()
        self.trades: pd.DataFrame = pd.DataFrame()
        self.candles: pd.DataFrame = pd.DataFrame()
        self.matched: pd.DataFrame = pd.DataFrame()
        self.price_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.tables: dict[str, pd.DataFrame] = {}
        self.report_lines: list[str] = []

    # -- loading ---------------------------------------------------------- #
    def load(self) -> None:
        self.dep = _load_table(_find_file(self.data_dir, "deploy"), "deployments")
        self.trades = _load_table(_find_file(self.data_dir, "trade"), "bot trades")
        self.candles = _load_table(_find_file(self.data_dir, "candle"), "candles")
        if not self.candles.empty:
            self.candles = self.candles.sort_values(
                [find_column(self.candles, "token_id"), find_column(self.candles, "time")])
        if self.trades.empty:
            raise RuntimeError("No bot-trade dataset - Part 1 impossible.")
        self._build_price_cache()
        logger.info("Loaded: deployments=%d trades=%d candles=%d",
                    len(self.dep), len(self.trades), len(self.candles))

    def _build_price_cache(self) -> None:
        if self.candles.empty:
            return
        mint_col = find_column(self.candles, "token_id")
        time_col = find_column(self.candles, "time")
        price_col = find_column(self.candles, "price")
        if not (mint_col and time_col and price_col):
            logger.warning("Candle table missing mint/time/price columns; "
                           "price lookups disabled.")
            return
        g = self.candles.groupby(self.candles[mint_col].astype(str))
        for mint, sub in g:
            t = _numeric(sub[time_col]).to_numpy()
            p = _numeric(sub[price_col]).to_numpy()
            if len(t):
                self.price_cache[mint] = (t, p)

    def _price_at(self, mint: str, t: float) -> float | None:
        hit = self.price_cache.get(str(mint))
        if hit is None:
            return None
        times, prices = hit
        i = int(np.searchsorted(times, t, side="right") - 1)
        return None if i < 0 else float(prices[i])

    def _last_price(self, mint: str) -> float | None:
        hit = self.price_cache.get(str(mint))
        return None if hit is None or not len(hit[0]) else float(hit[1][-1])

    # -- preprocessing ----------------------------------------------------- #
    def _prepare(self) -> None:
        dep = self.dep.copy()
        tr = self.trades.copy()
        # wallet filter is a no-op on the fixture (all rows are the target).
        wallet_col = find_column(tr, "trade_wallet")
        if wallet_col is not None:
            tr = tr.loc[tr[wallet_col] == TARGET_WALLET]
        if tr.empty:
            raise RuntimeError("No rows for the target wallet.")
        for df, tname in ((dep, "deploy_time"), (tr, "time")):
            col = find_column(df, tname)
            if col is None:
                raise RuntimeError(f"Missing {tname} column.")
            df[f"_ts"] = _numeric(df[col])
            df[f"_dt"] = coerce_datetime(df[col])
        for df, sname in ((dep, "deploy_slot"), (tr, "slot")):
            col = find_column(df, sname)
            df[f"_slot"] = _numeric(df[col]) if col else np.nan
        dep["_mint"] = dep[find_column(dep, "token_id")].astype(str)
        tr["_mint"] = tr[find_column(tr, "token_id")].astype(str)
        tr["_side"] = tr[find_column(tr, "trade_side")].astype(
            str).str.strip().str.lower().map(SIDE_MAP) if find_column(
                tr, "trade_side") else "buy"
        tr["_tx_index"] = _numeric(tr[find_column(tr, "tx_index")]) if find_column(
            tr, "tx_index") else np.nan
        dep["_tx_index"] = _numeric(dep[find_column(dep, "tx_index")]) if find_column(
            dep, "tx_index") else np.nan
        tr["_fee"] = _numeric(tr[find_column(tr, "fee")]) if find_column(tr, "fee") else 0.0
        self.dep, self.trades = dep, tr

    # -- matching ---------------------------------------------------------- #
    def match(self) -> None:
        self._prepare()
        buys = self.trades.loc[self.trades["_side"] == "buy"].copy()
        if buys.empty:
            raise RuntimeError("No buy rows classified; cannot analyze entries.")
        buys["_r"] = np.arange(len(buys))
        m = buys.merge(self.dep[["_mint", "_slot", "_ts", "_tx_index"]],
                       on="_mint", how="left", suffixes=("", "_dep"))
        m = m.loc[m["_slot_dep"].notna()]
        # first bot buy per token (its entry)
        m = m.sort_values(["_mint", "_ts"]).drop_duplicates("_mint", keep="first")
        m["slot_latency"] = m["_slot"] - m["_slot_dep"]
        m["time_latency_s"] = m["_ts"] - m["_ts_dep"]
        m["tx_index_gap"] = m["_tx_index"] - m["_tx_index_dep"]
        m["zero_block"] = m["slot_latency"] == 0
        m["next_slot"] = m["slot_latency"] == 1
        m["later_entry"] = m["slot_latency"] > 1
        m["same_transaction"] = m["zero_block"] & (m["tx_index_gap"] == 0)
        m["next_transaction"] = m["zero_block"] & (m["tx_index_gap"] == 1)
        m["later_transaction"] = m["zero_block"] & (m["tx_index_gap"] > 1)
        self.matched = m
        logger.info("Matched %d bot buys to deployments.", len(m))

    # -- entry behavior ---------------------------------------------------- #
    def entry_behavior(self) -> pd.DataFrame:
        buys = self.trades.loc[self.trades["_side"] == "buy"]
        size_col = find_column(buys, "trade_amount")
        size = _numeric(buys[size_col]).dropna() if size_col else pd.Series(dtype=float)
        rows = {
            "tokens_bought": int(self.matched["_mint"].nunique()),
            "buy_transactions": int(len(buys)),
            "sell_transactions": int((self.trades["_side"] == "sell").sum()),
            "entry_size_mean": float(size.mean()) if len(size) else np.nan,
            "entry_size_median": float(size.median()) if len(size) else np.nan,
            "entry_size_std": float(size.std()) if len(size) else np.nan,
            "entry_size_q25": float(size.quantile(0.25)) if len(size) else np.nan,
            "entry_size_q75": float(size.quantile(0.75)) if len(size) else np.nan,
            "entry_size_min": float(size.min()) if len(size) else np.nan,
            "entry_size_max": float(size.max()) if len(size) else np.nan,
            "entry_size_column": size_col or "unavailable",
            "entry_size_note": ("amount column used for entry size; in the fixture "
                                "buys report SOL spent"),
        }
        return pd.DataFrame([rows])

    # -- latency ----------------------------------------------------------- #
    def latency(self) -> pd.DataFrame:
        m = self.matched
        n = len(m)
        zero = int(m["zero_block"].sum())
        nxt = int(m["next_slot"].sum())
        later = int(m["later_entry"].sum())
        same_tx = int(m["same_transaction"].sum())
        next_tx = int(m["next_transaction"].sum())
        later_tx = int(m["later_transaction"].sum())
        other_block_tx = int(n - same_tx - next_tx - later_tx)
        slot_lat = m["slot_latency"].dropna()
        rows = {
            "tokens_matched": n,
            "zero_block_entries": zero,
            "zero_block_pct": 100.0 * zero / n if n else 0.0,
            "next_slot_entries": nxt,
            "next_slot_pct": 100.0 * nxt / n if n else 0.0,
            "later_entries": later,
            "later_pct": 100.0 * later / n if n else 0.0,
            "latency_slots_mean": float(slot_lat.mean()),
            "latency_slots_median": float(slot_lat.median()),
            "latency_slots_std": float(slot_lat.std()),
            "latency_slots_max": int(slot_lat.max()) if len(slot_lat) else np.nan,
            "latency_seconds_mean": float(m["time_latency_s"].mean()),
            "latency_seconds_median": float(m["time_latency_s"].median()),
            "latency_seconds_std": float(m["time_latency_s"].std()),
            "same_transaction_as_deploy": same_tx,
            "same_transaction_pct": 100.0 * same_tx / n if n else 0.0,
            "next_transaction_in_block": next_tx,
            "next_transaction_pct": 100.0 * next_tx / n if n else 0.0,
            "later_transaction_in_block": later_tx,
            "later_transaction_pct": 100.0 * later_tx / n if n else 0.0,
            "bought_in_deployment_block": zero,
            "bought_in_deployment_block_pct": 100.0 * zero / n if n else 0.0,
            "same_bundle_inferred": same_tx,
            "same_bundle_note": ("same-transaction entries are the best available "
                                 "proxy for same-bundle (Jito) entries; explicit "
                                 "bundle metadata is not available in the data"),
        }
        return pd.DataFrame([rows])

    # -- holding ----------------------------------------------------------- #
    def holding(self) -> pd.DataFrame:
        tr = self.trades
        sells = tr.loc[tr["_side"] == "sell"].copy()
        rows_list: list[dict[str, Any]] = []
        for mint, g in sells.groupby("_mint"):
            buy_row = self.matched.loc[self.matched["_mint"] == mint]
            if not len(buy_row):
                continue
            buyt = float(buy_row["_ts"].min())
            first_sell = float(g["_ts"].min())
            last_sell = float(g["_ts"].max())
            buy_slot = float(buy_row["_slot"].min())
            first_sell_slot = float(g["_slot"].min())
            rows_list.append({
                "mint": mint,
                "first_sell_time": first_sell,
                "last_sell_time": last_sell,
                "hold_seconds_first_sell": first_sell - buyt,
                "hold_seconds_final_sell": last_sell - buyt,
                "hold_slots_first_sell": first_sell_slot - buy_slot,
                "n_sells": int(len(g)),
                "n_buys": int((tr["_mint"] == mint).sum()),
            })
        held = pd.DataFrame(rows_list)
        n_sold = len(held)
        never_sold = int(self.matched["_mint"].nunique() - n_sold)
        hold_first = held["hold_seconds_first_sell"] if n_sold else pd.Series(dtype=float)
        hold_final = held["hold_seconds_final_sell"] if n_sold else pd.Series(dtype=float)
        sells_per_token = held["n_sells"] if n_sold else pd.Series(dtype=float)
        partial = int((held["n_sells"] > 1).sum()) if n_sold else 0
        burn_col = next((c for c in tr.columns if "burn" in c.lower()), None)
        rows = {
            "tokens_with_any_sell": n_sold,
            "tokens_never_sold": never_sold,
            "hold_seconds_mean": float(hold_first.mean()) if len(hold_first) else np.nan,
            "hold_seconds_median": float(hold_first.median()) if len(hold_first) else np.nan,
            "hold_seconds_std": float(hold_first.std()) if len(hold_first) else np.nan,
            "hold_seconds_final_sell_mean": float(hold_final.mean()) if len(hold_final) else np.nan,
            "hold_seconds_final_sell_median": float(hold_final.median()) if len(hold_final) else np.nan,
            "sells_per_token_mean": float(sells_per_token.mean()) if len(sells_per_token) else np.nan,
            "sells_per_token_median": float(sells_per_token.median()) if len(sells_per_token) else np.nan,
            "single_sell_full_exit": int((held["n_sells"] == 1).sum()) if n_sold else 0,
            "multi_sell_partial_exit": partial,
            "partial_exit_frequency": partial / n_sold if n_sold else 0.0,
            "burn_detected": burn_col is not None,
            "burn_note": (f"no burn column present ({burn_col})" if burn_col is None
                          else "burn column exists but counts are not verifiable"),
        }
        self.held = held
        return pd.DataFrame([rows])

    # -- P&L --------------------------------------------------------------- #
    def performance(self) -> pd.DataFrame:
        """Per-token realized P&L from candle prices (documented basis)."""
        if not self.price_cache:
            logger.warning("No candle prices available; P&L statistics unavailable.")
            return pd.DataFrame([{"pnote": "no candle price data - P&L unavailable"}])
        pos = self.matched.copy()
        cost_col = "sol_spent" if "sol_spent" in self.trades.columns else "amount"
        buyst = self.trades.loc[self.trades["_side"] == "buy"].copy()
        costs = buyst.groupby("_mint")[cost_col].sum()
        costs = costs if pd.api.types.is_numeric_dtype(costs) else pd.to_numeric(costs, errors="coerce")
        pos["entry_cost"] = pos["_mint"].map(costs).fillna(0.0)
        pos["entry_price"] = pos.apply(
            lambda r: self._price_at(r["_mint"], r["_ts"]), axis=1)
        pos["token_qty"] = pos["entry_cost"] / pos["entry_price"].replace(0, np.nan)
        rows_list: list[dict[str, Any]] = []
        sells = self.trades.loc[self.trades["_side"] == "sell"]
        for _, r in pos.iterrows():
            mint = r["_mint"]
            sg = sells.loc[sells["_mint"] == mint]
            closed = len(sg) > 0
            exit_price = None
            exit_time = None
            if closed:
                first = sg.sort_values("_ts").iloc[0]
                exit_time = float(first["_ts"])
                exit_price = self._price_at(mint, exit_time)
            if exit_price is None and closed:
                exit_price = self._price_at(mint, float(sg["_ts"].max()))
            qty = r["token_qty"]
            if closed and exit_price is not None and qty and qty > 0:
                proceeds = qty * exit_price
                fees = float(sg["_fee"].sum())
                net = proceeds - r["entry_cost"] - fees
                roi = net / r["entry_cost"] if r["entry_cost"] else 0.0
                rows_list.append({
                    "mint": mint, "entry_time": r["_ts"], "entry_cost": r["entry_cost"],
                    "entry_price": r["entry_price"], "token_qty": qty,
                    "exit_time": exit_time, "exit_price": exit_price,
                    "proceeds": proceeds, "fees": fees, "net_pnl": net, "roi": roi,
                    "closed": True, "n_sells": int(len(sg)),
                })
            else:
                last = self._last_price(mint)
                unreal = 0.0
                if last is not None and qty and qty > 0:
                    unreal = qty * last - r["entry_cost"]
                rows_list.append({
                    "mint": mint, "entry_time": r["_ts"], "entry_cost": r["entry_cost"],
                    "entry_price": r["entry_price"], "token_qty": qty,
                    "exit_time": np.nan, "exit_price": np.nan, "proceeds": np.nan,
                    "fees": 0.0, "net_pnl": np.nan, "roi": np.nan,
                    "closed": False, "n_sells": int(len(sg)),
                    "unrealized_pnl_at_last_candle": unreal,
                })
        per_token = pd.DataFrame(rows_list)
        per_token.to_csv(TABLES_DIR / "competitor_positions_pnl.csv", index=False)

        closed = per_token.loc[per_token["closed"]]
        net = closed["net_pnl"].to_numpy(dtype=float)
        rois = closed["roi"].to_numpy(dtype=float)
        if len(net) == 0:
            return pd.DataFrame([{"hit_rate": 0.0, "note": "no closed positions"}])
        wins = net[net > 0]
        losses = net[net < 0]
        t, eq = equity_path(per_token.loc[per_token["closed"], "exit_time"].to_numpy(),
                            net, start_capital=0.0)
        dd = max_drawdown(eq)
        stats = trade_stats(net, net, rois, per_token.loc[per_token["closed"], "entry_cost"].to_numpy())
        rows = {
            "closed_positions": int(len(closed)),
            "open_positions": int(len(per_token) - len(closed)),
            "hit_rate": float((net > 0).mean()),
            "win_rate": float((net > 0).mean()),
            "loss_rate": float((net <= 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "median_pnl": float(np.median(net)),
            "mean_pnl": float(net.mean()),
            "pnl_std": float(net.std(ddof=1)) if len(net) > 1 else 0.0,
            "total_pnl": float(net.sum()),
            "median_roi": float(np.median(rois)),
            "mean_roi": float(rois.mean()),
            "roi_std": float(rois.std(ddof=1)) if len(rois) > 1 else 0.0,
            "best_trade": float(net.max()),
            "worst_trade": float(net.min()),
            "max_drawdown": float(dd["max_drawdown"]),
            "max_drawdown_pct": float(dd["max_drawdown_pct"]),
            "pnl_basis": ("candle price at first-sell time * qty "
                          "(cost / entry-price); sell sol_spent is 0 in fixture "
                          "so trade-level proceeds are unavailable"),
        }
        self.per_token = per_token
        self.equity_path = (t, eq)
        return pd.DataFrame([rows])

    # -- figures ----------------------------------------------------------- #
    def figures(self) -> None:
        BEHAV_FIGS.mkdir(parents=True, exist_ok=True)
        buys = self.trades.loc[self.trades["_side"] == "buy"]
        size_col = find_column(buys, "trade_amount")
        size = _numeric(buys[size_col]).dropna() if size_col else pd.Series(dtype=float)

        # 1. entry size distribution
        if len(size):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(size, bins=40, color="#1f77b4", edgecolor="white")
            ax.axvline(size.median(), color="k", ls="--", lw=1.2,
                       label=f"median {size.median():.4f}")
            ax.set_xlabel("entry size (SOL)")
            ax.set_ylabel("number of buy transactions")
            ax.set_title("Bot entry-size distribution")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(BEHAV_FIGS / "entry_size_distribution.png", dpi=150)
            plt.close(fig)

        # 2. entry latency histogram (slots)
        m = self.matched
        if "slot_latency" in m.columns:
            sl = m["slot_latency"].dropna()
            if len(sl):
                fig, ax = plt.subplots(figsize=(7, 4.5))
                ax.hist(sl, bins=max(2, min(50, sl.nunique())),
                        color="#2ca02c", edgecolor="white")
                ax.set_xlabel("deployment to first bot buy (slots)")
                ax.set_ylabel("tokens")
                ax.set_title("Bot entry latency in slots")
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(BEHAV_FIGS / "entry_latency_histogram.png", dpi=150)
                plt.close(fig)

        # 3. zero-block vs delayed entries
        if "zero_block" in m.columns:
            zero = int(m["zero_block"].sum())
            nxt = int(m["next_slot"].sum())
            later = int(m["later_entry"].sum())
            fig, ax = plt.subplots(figsize=(6, 4.2))
            ax.bar(["zero block", "next slot", "later"],
                   [zero, nxt, later], color=["#d62728", "#ff7f0e", "#1f77b4"])
            for i, v in enumerate((zero, nxt, later)):
                ax.text(i, v, f"{v}\n{100*v/len(m):.1f}%", ha="center",
                        va="bottom", fontsize=9)
            ax.set_ylabel("tokens")
            ax.set_title("Zero-block vs delayed entries")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(BEHAV_FIGS / "zero_block_vs_delayed.png", dpi=150)
            plt.close(fig)

        # 4. hold-time distribution
        if getattr(self, "held", None) is not None and len(self.held):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            h = self.held["hold_seconds_first_sell"].dropna() / 3600.0
            if len(h):
                ax.hist(h, bins=40, color="#9467bd", edgecolor="white")
                ax.axvline(h.median(), color="k", ls="--", lw=1.2,
                           label=f"median {h.median():.2f} h")
                ax.set_xlabel("hold time to first sell (hours)")
                ax.set_ylabel("tokens")
                ax.set_title("Bot holding-time distribution")
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(BEHAV_FIGS / "hold_time_distribution.png", dpi=150)
                plt.close(fig)

        # 5. sells per token
        if getattr(self, "held", None) is not None and len(self.held):
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            counts = self.held["n_sells"].value_counts().sort_index()
            ax.bar(counts.index.astype(str), counts.values, color="#17becf")
            ax.set_xlabel("number of sell transactions per token")
            ax.set_ylabel("tokens")
            ax.set_title("Number of sells per token")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(BEHAV_FIGS / "sells_per_token.png", dpi=150)
            plt.close(fig)

        # 6. per-trade P&L distribution
        if getattr(self, "per_token", None) is not None:
            closed = self.per_token.loc[self.per_token["closed"], "net_pnl"].dropna()
            if len(closed):
                fig, ax = plt.subplots(figsize=(7, 4.5))
                ax.hist(closed, bins=40, color="#7f7f7f", edgecolor="white")
                ax.axvline(0, color="k", lw=1.0)
                ax.set_xlabel("net P&L (SOL)")
                ax.set_ylabel("tokens")
                ax.set_title("Per-trade P&L distribution (closed positions)")
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(BEHAV_FIGS / "pnl_distribution.png", dpi=150)
                plt.close(fig)

        # 7. cumulative equity curve
        if getattr(self, "equity_path", None) is not None:
            t, eq = self.equity_path
            if len(t) > 1:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.plot(t, eq, lw=1.8, color="#1f77b4")
                ax.axhline(0, color="gray", ls="--", lw=0.8)
                ax.set_xlabel("time (epoch seconds)")
                ax.set_ylabel("cumulative net P&L (SOL)")
                ax.set_title("Cumulative equity - realized positions")
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(BEHAV_FIGS / "equity_curve.png", dpi=150)
                plt.close(fig)

        # 8. win/loss comparison
        if getattr(self, "per_token", None) is not None:
            closed = self.per_token.loc[self.per_token["closed"], "net_pnl"].dropna()
            if len(closed):
                wins = closed[closed > 0]
                losses = closed[closed <= 0]
                fig, ax = plt.subplots(figsize=(6.4, 4.2))
                data = [wins.to_numpy(), losses.to_numpy()]
                bp = ax.boxplot(data, tick_labels=["wins", "losses / breakeven"],
                                patch_artist=True)
                for patch, color in zip(bp["boxes"], ("#2ca02c", "#d62728")):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.6)
                ax.set_ylabel("net P&L (SOL)")
                ax.set_title(f"Win/loss comparison ({len(wins)} wins, "
                             f"{len(losses)} losses/breakeven)")
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                fig.savefig(BEHAV_FIGS / "win_loss_comparison.png", dpi=150)
                plt.close(fig)

    # -- outputs ----------------------------------------------------------- #
    def write_report(self) -> None:
        lines = [
            "# Part 1 - Behavioral Analysis of the Target Bot", "",
            f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
            f"Target wallet: `{TARGET_WALLET}`", "",
            "> Every statistic is computed from the supplied bot-trade and "
            "deployment records. P&L is estimated from candle prices when "
            "trade-level SOL proceeds are unavailable; the basis is reported in "
            "`pnl_statistics.csv`.", "",
        ]
        for section, df in (("Entry behavior", "entry"),
                            ("Entry latency", "latency"),
                            ("Holding behavior", "holding"),
                            ("Performance", "performance")):
            tab = self.tables.get(section)
            if tab is None:
                continue
            lines.append(f"## {section}", "")
            for _, r in tab.iterrows():
                for col in tab.columns:
                    v = r[col]
                    if isinstance(v, float):
                        lines.append(f"* **{col}**: {v:,.4f}")
                    else:
                        lines.append(f"* **{col}**: {v}")
                lines.append("")
        lines.append("## Figures")
        lines.append("")
        for name in sorted(p.name for p in BEHAV_FIGS.glob("*.png")):
            lines.append(f"* `figures/behavioral/{name}`")
        lines.append("## Limitations")
        lines.append("")
        lines.append("* P&L uses candle prices at first-sell time (hourly "
                     "resolution in the fixture).")
        lines.append("* Open positions are excluded from realized P&L.")
        lines.append("* Same-bundle entries are inferred from same-transaction "
                     "entries; no explicit bundle metadata is available.")
        lines.append("* Burn usage is not identifiable from the provided columns.")
        (REPORTS_DIR / "behavioral_analysis.md").write_text(
            "\n".join(lines), encoding="utf-8")

    def run(self) -> None:
        self.load()
        self.match()
        tabs = {
            "entry": self.entry_behavior(),
            "latency": self.latency(),
            "holding": self.holding(),
            "performance": self.performance(),
        }
        for key, df in tabs.items():
            df.to_csv(TABLES_DIR / f"behavioral_{key}_statistics.csv", index=False)
            self.tables[key] = df
        self.figures()
        self.write_report()
        for key, df in tabs.items():
            logger.info("behavioral %s:\n%s", key, df.to_string(index=False))
        logger.info("Behavioral analysis complete. Figures in %s", BEHAV_FIGS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part 1 - behavioral analysis")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        BehavioralAnalyzer(args.data).run()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        logger.exception("Behavioral analysis failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
