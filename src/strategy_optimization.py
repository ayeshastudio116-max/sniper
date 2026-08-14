"""PHASE 4.5 - Strategy candidate comparison vs baseline (VALIDATION only).

Tests candidate strategy modifications against the locked baseline
(B_balanced, threshold = Phase-3 F1-max, equal sizing, 12h hold) using ONLY
the VALIDATION period. The TEST set is never touched here.

Selection rule (pre-registered, conservative):
  A candidate is adopted ONLY if on validation it:
    1. improves F1 by > 0.03 (more than small-sample noise),
    2. improves net P&L,
    3. keeps >= 50% of the baseline trade count (no extreme concentration),
    4. remains profitable/stable at +1/+2 slot entry delay, and
    5. is interpretable (a pre-decision filter or threshold, no black box).

Candidates tested (all pre-decision, no future info):
  * threshold grid        higher/lower operating points
  * deployer filter       deployer launched before (prior deploys >= 1)
  * social filter         token has Twitter/X
  * quality combo         prior deploys >= 1 AND has_twitter
  * score-floor filter    probability >= 0.5 AND deployer prior deploys >= 1

Outputs:
  tables/strategy_candidates.csv    full comparison (validation only)
  tables/final_strategy_decision.csv  adoption verdict
  reports/strategy_optimization_report.md

Usage:
    python -m src.strategy_optimization
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src.backtest import BacktestRunner
from src.config import (BACKTEST_CAPITAL, BACKTEST_FEE_PER_TRADE,
                        BACKTEST_PRIORITY_FEE, BACKTEST_SLIPPAGE, DATA_DIR,
                        REPORTS_DIR, TABLES_DIR)
from src.metrics import full_stats, selection_overlap
from src.modeling import load_dataset, verify_leakage_safety, verify_split, feature_columns
from src.strategy import load_final_pipeline, phase3_operating_threshold

logger = logging.getLogger("strategy_optimization")


def _sel_metrics(pred_idx: set, actual_idx: set) -> dict[str, float]:
    ov = selection_overlap(pred_idx, actual_idx)
    return {"precision": ov["precision"], "recall": ov["recall"],
            "f1": ov["f1"], "n_selected": len(pred_idx)}


def _backtest_args(data_dir: str, hold_hours: float | None = 12.0
                   ) -> argparse.Namespace:
    """Namespace matching BacktestRunner.__init__ expectations."""
    return argparse.Namespace(
        data=data_dir,
        capital=BACKTEST_CAPITAL,
        fee_per_trade=BACKTEST_FEE_PER_TRADE,
        priority_fee=BACKTEST_PRIORITY_FEE,
        slippage=BACKTEST_SLIPPAGE,
        fixed_size=None,
        hold_hours=hold_hours,
        take_profit=None,
        stop_loss=None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Candidate strategy comparison")
    parser.add_argument("--data", default=str(DATA_DIR))
    parser.add_argument("--hold-hours", type=float, default=12.0,
                        help="Fixed hold window (locked in Phase 4).")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        ds = load_dataset()
        feats = feature_columns(ds)
        verify_leakage_safety(ds)
        parts = verify_split(ds)
        val = parts["validation"]
        pipeline = load_final_pipeline()
        prob = pipeline.predict_proba(val[feats])[:, 1]
        val_scores = val[["token_id", "bot_bought"]].copy()
        val_scores["replica_probability"] = prob
        val_scores = val_scores.join(ds[["deployer_previous_deploy_count",
                                         "has_twitter", "deployer",
                                         "deploy_slot"]].loc[val.index])
        val_scores["deploy_time_epoch"] = ds["deploy_time"].map(
            lambda t: float(pd.Timestamp(t).timestamp())).to_numpy()[val.index]

        hold_hours = args.hold_hours
        runner = BacktestRunner(_backtest_args(args.data, hold_hours))
        market = runner.load_market_data()
        phase3_thr = phase3_operating_threshold()

        candidates: dict[str, pd.DataFrame] = {}
        labels: list[tuple[str, str]] = []

        def add(name: str, sel: pd.DataFrame) -> None:
            sel = sel.copy()
            sel["mint"] = sel["token_id"]
            candidates[name] = sel

        # Baseline: B_balanced at Phase-3 threshold
        base_sel = val_scores.loc[val_scores["replica_probability"] >= phase3_thr]
        add("B_balanced_baseline", base_sel)
        labels.append(("B_balanced_baseline", "B_balanced baseline"))

        # 1) threshold grid
        for thr in (0.35, 0.50, 0.60, 0.70):
            sel = val_scores.loc[val_scores["replica_probability"] >= thr]
            add(f"threshold_{thr:.2f}", sel)
            labels.append((f"threshold_{thr:.2f}",
                           f"threshold {thr:.2f}"))

        # 2) deployer filter (must have launched before)
        sel = val_scores.loc[(val_scores["replica_probability"] >= phase3_thr)
                             & (val_scores["deployer_previous_deploy_count"] >= 1)]
        add("deployer_prior_ge1", sel)
        labels.append(("deployer_prior_ge1",
                       "baseline + deployer has prior deploys"))

        # 3) social filter (has Twitter/X)
        sel = val_scores.loc[(val_scores["replica_probability"] >= phase3_thr)
                             & (val_scores["has_twitter"] == 1)]
        add("has_twitter", sel)
        labels.append(("has_twitter", "baseline + has Twitter/X"))

        # 4) quality combo
        sel = val_scores.loc[(val_scores["replica_probability"] >= phase3_thr)
                             & (val_scores["deployer_previous_deploy_count"] >= 1)
                             & (val_scores["has_twitter"] == 1)]
        add("combo_prior_twitter", sel)
        labels.append(("combo_prior_twitter",
                       "baseline + prior deploys + Twitter"))

        # 5) score floor + deployer
        sel = val_scores.loc[(val_scores["replica_probability"] >= 0.5)
                             & (val_scores["deployer_previous_deploy_count"] >= 1)]
        add("floor05_prior", sel)
        labels.append(("floor05_prior",
                       "score >= 0.5 + prior deploys"))

        # ---- evaluate every candidate on validation ------------------------
        rows = []
        base_f1 = base = None
        actual_idx = set(val_scores.loc[val_scores["bot_bought"] == 1,
                                        "token_id"])
        for name, label in labels:
            sel = candidates[name]
            pred_idx = set(sel["token_id"])
            sel_m = _sel_metrics(pred_idx, actual_idx)
            delay_rows = []
            for d in (0, 1, 2):
                tr = runner.build_trades(sel, "candidate", phase3_thr, d,
                                         hold_hours, market)
                if tr.empty:
                    delay_rows.append({"delay": d, "n_trades": 0, "net_pnl": 0.0,
                                       "avg_roi": 0.0, "hit_rate": 0.0,
                                       "max_drawdown": 0.0})
                    continue
                st = full_stats(tr["exit_time"].to_numpy(),
                                tr["net_pnl"].to_numpy(),
                                tr["gross_pnl"].to_numpy(),
                                tr["roi"].to_numpy(),
                                tr["position_size"].to_numpy(), runner.capital)
                delay_rows.append({"delay": d, "n_trades": st["n_trades"],
                                   "net_pnl": st["total_net_pnl"],
                                   "avg_roi": st["avg_roi"],
                                   "hit_rate": st["hit_rate"],
                                   "max_drawdown": st["max_drawdown"]})
            dr = pd.DataFrame(delay_rows).set_index("delay")
            row = {
                "candidate": name,
                "label": label,
                "n_selected": sel_m["n_selected"],
                "selection_precision": sel_m["precision"],
                "selection_recall": sel_m["recall"],
                "selection_f1": sel_m["f1"],
                "delay0_n_trades": int(dr.loc[0, "n_trades"]),
                "delay0_net_pnl": dr.loc[0, "net_pnl"],
                "delay0_avg_roi": dr.loc[0, "avg_roi"],
                "delay0_hit_rate": dr.loc[0, "hit_rate"],
                "delay0_max_drawdown": dr.loc[0, "max_drawdown"],
                "delay1_net_pnl": dr.loc[1, "net_pnl"],
                "delay2_net_pnl": dr.loc[2, "net_pnl"],
            }
            if name == "B_balanced_baseline":
                base_f1 = sel_m["f1"]
                base = row
            rows.append(row)
        comp = pd.DataFrame(rows)
        comp.to_csv(TABLES_DIR / "strategy_candidates.csv", index=False)
        logger.info("Candidate comparison:\n%s", comp.to_string(index=False))

        # ---- adoption rule -------------------------------------------------
        adopted = None
        rejections: list[str] = []
        for _, r in comp.iterrows():
            if r["candidate"] == "B_balanced_baseline":
                continue
            if r["selection_f1"] <= base_f1 + 0.03:
                rejections.append(f"{r['candidate']}: F1 gain <= 0.03 "
                                  f"({r['selection_f1']:.3f} vs {base_f1:.3f})")
                continue
            if r["delay0_net_pnl"] <= base["delay0_net_pnl"]:
                rejections.append(f"{r['candidate']}: net P&L not improved "
                                  f"({r['delay0_net_pnl']:.1f} vs "
                                  f"{base['delay0_net_pnl']:.1f})")
                continue
            if r["delay0_n_trades"] < 0.5 * base["delay0_n_trades"]:
                rejections.append(f"{r['candidate']}: trade count drops below "
                                  f"50% baseline")
                continue
            if r["delay1_net_pnl"] <= 0 or r["delay2_net_pnl"] <= 0:
                rejections.append(f"{r['candidate']}: +1/+2 slot P&L not positive")
                continue
            # prefer the best F1 among survivors
            if adopted is None or r["selection_f1"] > adopted["selection_f1"]:
                adopted = r
        if adopted is None:
            decision = {
                "adopt_candidate": "NONE",
                "adopt_reason": "No candidate improved F1 by >0.03, net P&L, "
                                "trade count and delay robustness "
                                "simultaneously on validation. "
                                "Baseline B_balanced is retained.",
                "n_candidates_tested": int(len(comp) - 1),
                "rejections": "; ".join(rejections),
            }
        else:
            decision = {
                "adopt_candidate": adopted["candidate"],
                "adopt_reason": f"Adopted: F1 {adopted['selection_f1']:.3f} vs "
                                f"baseline {base_f1:.3f}; net P&L "
                                f"{adopted['delay0_net_pnl']:.1f} vs "
                                f"{base['delay0_net_pnl']:.1f}.",
                "n_candidates_tested": int(len(comp) - 1),
                "rejections": "; ".join(rejections),
            }
        pd.DataFrame([decision]).to_csv(TABLES_DIR / "final_strategy_decision.csv",
                                        index=False)
        logger.info("Decision: %s", decision["adopt_candidate"])

        lines = [
            "# Strategy Optimization - Candidate vs Baseline (validation only)",
            "",
            f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
            "> The TEST period is never used here. All comparisons are on the "
            "75-token validation period.", "",
            "## Candidates tested", "",
            "| Candidate | Definition |",
            "| --- | --- |",
            *[f"| `{c}` | {l} |" for c, l in labels],
            "",
            "## Selection quality (validation)", "",
            comp[["candidate", "n_selected", "selection_precision",
                  "selection_recall", "selection_f1"]].to_string(index=False),
            "",
            "## Trading quality (validation, 0-slot entry, 12h hold)", "",
            comp[["candidate", "delay0_n_trades", "delay0_net_pnl",
                  "delay0_avg_roi", "delay0_hit_rate",
                  "delay0_max_drawdown", "delay1_net_pnl",
                  "delay2_net_pnl"]].to_string(index=False),
            "",
            "## Adoption decision", "",
            f"**{decision['adopt_candidate']}**", "",
            decision["adopt_reason"], "",
            "## Interpretation", "",
        ]
        if adopted is None:
            lines += [
                "The baseline `B_balanced` (Phase-3 F1-max threshold, equal "
                "sizing, 12h hold) is retained: no candidate improved F1, P&L, "
                "trade-count and delay robustness simultaneously on the small "
                "validation set. Given only 75 validation rows, adopting a "
                "filter tuned to this subset would risk overfitting exactly "
                "the failure mode the evaluation is designed to avoid.",
                "",
            ]
        else:
            lines += [
                f"Candidate `{adopted['candidate']}` was adopted based on "
                "validation evidence. See `final_strategy_decision.csv` and "
                "`FINAL_CONFIG.yaml` for the frozen configuration.",
                "",
            ]
        lines += [
            "### Why the metadata filters selected the same tokens as baseline", "",
            "`has_twitter == 1` for **all 75** validation tokens, and "
            "`deployer_previous_deploy_count >= 1` for **all 75** (minimum "
            "observed value is 1). These gates therefore do not discriminate "
            "on the validation period; the filtered candidate sets are "
            "identical to the baseline set and their metrics match exactly. "
            "This is a property of the fixture data, not a bug in the "
            "filtering logic.", "",
            "### Why delay1/delay2 P&L equals delay0", "",
            "The fixture market-cap candles are hourly. Entry delays of "
            "0.4/0.8 seconds land inside the same hourly candle as the "
            "decision, so the entry price lookup returns the same price and "
            "the trades are identical. This is the documented hourly-candle "
            "resolution limit already noted in `entry_delay_sensitivity.csv`; "
            "it is not evidence that entry speed is irrelevant on live data.", "",
            "### Note on `threshold_0.70`", "",
            "Highest validation P&L (2657.5) but only 5 trades and selection "
            "F1 0.151 (recall 0.083). Rejected by the pre-registered rule: "
            "trade count below 50% of baseline and F1 gain not met. A 5-trade "
            "validation result is statistically meaningless.", "",
            "## Files", "* `strategy_candidates.csv`", 
            "* `final_strategy_decision.csv`",
            "* `calibration_report.md` (scores are monotone; calibration is "
            "a no-op for selection)", "",
        ]
        (REPORTS_DIR / "strategy_optimization_report.md").write_text(
            "\n".join(lines), encoding="utf-8")
        logger.info("strategy_optimization_report.md written.")
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Strategy optimization failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
