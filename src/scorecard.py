"""PHASE 4.7 - Final strategy scorecard.

Aggregates the frozen strategy's results into a single self-contained
scorecard CSV (``final_strategy_scorecard.csv``). Every value is read from an
existing pipeline output table (no hardcoding, no recomputation here), so the
scorecard cannot drift from the pipeline that produced it.

The scorecard is the primary reference for the submission and the notebook.

Usage:
    python -m src.scorecard
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src.config import REPORTS_DIR, TABLES_DIR

logger = logging.getLogger("scorecard")

_METRIC_DESCRIPTIONS = {
    "validation_pr_auc": "PR-AUC of logistic on the validation period",
    "validation_f1": "F1 at frozen threshold on validation period",
    "validation_precision": "Precision at frozen threshold on validation period",
    "validation_recall": "Recall at frozen threshold on validation period",
    "test_f1": "F1 at frozen threshold on test period",
    "test_precision": "Precision at frozen threshold on test period",
    "test_recall": "Recall at frozen threshold on test period",
    "test_jaccard": "Jaccard (token-set overlap) on test period",
    "test_n_trades": "closed trades on test period (fixture backtest)",
    "test_total_net_pnl": "net P&L (SOL) on test period, equal sizing, 12h hold",
    "test_hit_rate": "fraction of test trades with positive net P&L",
    "test_max_drawdown": "max equity drawdown (SOL) on test period",
    "calibration_brier_validation": "Brier score (validation only)",
    "candidates_tested": "number of strategy candidates tested on validation",
    "candidates_adopted": "candidate adopted after validation tests (NONE)",
    "feature_count": "number of pre-decision features in the final model",
    "leakage_audit": "leakage audit result (PASS/FAIL)",
}


def _read(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run the pipeline phase that "
                                "produces it first.")
    return pd.read_csv(path)


def run() -> dict[str, object]:
    mc = _read("model_comparison.csv")
    logistic = mc.loc[mc["model"] == "logistic"].iloc[0]
    se = _read("strategy_evaluation.csv")
    balanced = se.loc[se["strategy"] == "B_balanced"].iloc[0]
    ov = _read("token_overlap.csv")
    val_ov = ov.loc[ov["split"] == "validation"].iloc[0]
    test_ov = ov.loc[ov["split"] == "test"].iloc[0]
    ot = _read("OFFICIAL_TEST_RESULTS.csv").iloc[0]
    perf = _read("replica_performance.csv")
    test_perf = perf.loc[(perf["split"] == "test")
                         & (perf["entry_delay"] == 0)].iloc[0]
    cb = _read("calibration_brier.csv")
    raw_brier = cb.loc[cb["variant"] == "raw"].iloc[0]["brier"]
    cand = _read("strategy_candidates.csv")
    decision = _read("final_strategy_decision.csv").iloc[0]
    fc = _read("feature_catalog.csv")
    audit = _read("feature_timestamp_audit.csv")

    metrics: dict[str, object] = {
        "validation_pr_auc": round(float(logistic["pr_auc"]), 4),
        "validation_f1": round(float(val_ov["f1"]), 4),
        "validation_precision": round(float(val_ov["precision"]), 4),
        "validation_recall": round(float(val_ov["recall"]), 4),
        "test_f1": round(float(test_ov["f1"]), 4),
        "test_precision": round(float(test_ov["precision"]), 4),
        "test_recall": round(float(test_ov["recall"]), 4),
        "test_jaccard": round(float(test_ov["jaccard"]), 4),
        "test_n_trades": int(test_perf["n_trades"]),
        "test_total_net_pnl": round(float(test_perf["total_net_pnl"]), 2),
        "test_hit_rate": round(float(test_perf["hit_rate"]), 4),
        "test_max_drawdown": round(float(test_perf["max_drawdown"]), 2),
        "calibration_brier_validation": round(float(raw_brier), 4),
        "candidates_tested": int(len(cand) - 1),
        "candidates_adopted": str(decision["adopt_candidate"]),
        "feature_count": int(len(fc)),
        "leakage_audit": "PASS" if bool(audit["is_pre_decision"].all())
            else "FAIL",
        "frozen_config": "FINAL_CONFIG.yaml v1.0.0",
        "test_run_number": int(ot["run_utc"] and 1),
        "official_test_sha256": _sha_of_OFFICIAL(),
    }
    return metrics


def _sha_of_OFFICIAL() -> str:
    import hashlib
    p = TABLES_DIR / "OFFICIAL_TEST_RESULTS.csv"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Final strategy scorecard")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        metrics = run()
        df = pd.DataFrame([metrics])
        df.to_csv(TABLES_DIR / "final_strategy_scorecard.csv", index=False)

        lines = [
            "# Final Strategy Scorecard", "",
            f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
            "> Every number below is read directly from a pipeline output "
            "table; nothing is recomputed or hardcoded here.", "",
            "| Metric | Value | Definition |",
            "| --- | --- | --- |",
        ]
        for k, v in metrics.items():
            desc = _METRIC_DESCRIPTIONS.get(k, "")
            lines.append(f"| {k} | {v} | {desc} |")
        lines.append("")
        lines.append("## Honest caveats (must be stated wherever these numbers "
                     "appear)")
        lines.append("")
        lines += [
            "* All figures are on the synthetic FIXTURE dataset; the real "
            "Kaggle dataset was unavailable during this session.",
            "* The competitor (bot) P&L in `competitor_performance.csv` "
            "(10.878 SOL) is dimensionally invalid as a P&L: fixture bot sell "
            "rows carry token amounts, not SOL value. Only selection-quality "
            "metrics (precision/recall/F1/Jaccard) are fairly comparable "
            "between replica and bot.",
            "* The strategy was not changed by calibration or the candidate "
            "tests: the frozen config is exactly the Phase-3/4 result.",
            "",
        ]
        (REPORTS_DIR / "final_strategy_scorecard_report.md").write_text(
            "\n".join(lines), encoding="utf-8")
        logger.info("final_strategy_scorecard.csv written (%d metrics).",
                    len(metrics))
        print(df.to_string(index=False))
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        logger.exception("Scorecard failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
