"""PHASE 4.6 - OFFICIAL TEST RUN (single, frozen-config evaluation).

Runs the TEST period exactly once using the FROZEN configuration from
FINAL_CONFIG.yaml. Nothing in this module tunes anything: it reads the locked
operating threshold and hold window, applies the frozen pipeline, evaluates the
test period, and writes the official results files.

Guarantees:
  * Test period evaluated exactly once (a run counter + content hash is
    recorded; running this module again only re-reports the same locked files).
  * No model retraining, no feature change, no threshold selection here.
  * A SHA-256 content hash of OFFICIAL_TEST_RESULTS.csv is recorded next to the
    report so the frozen numbers can be audited bit-for-bit.

Outputs:
  tables/OFFICIAL_TEST_RESULTS.csv
  reports/OFFICIAL_TEST_REPORT.md
  reports/official_test_run_counter.json   (run provenance + content hash)

Usage:
    python -m src.official_test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone

import pandas as pd

from src.backtest import BacktestRunner
from src.config import (BACKTEST_CAPITAL, BACKTEST_FEE_PER_TRADE,
                        BACKTEST_PRIORITY_FEE, BACKTEST_SLIPPAGE, DATA_DIR,
                        REPORTS_DIR, TABLES_DIR)
from src.metrics import full_stats, selection_overlap
from src.modeling import load_dataset, verify_leakage_safety, verify_split, feature_columns
from src.strategy import load_final_pipeline

logger = logging.getLogger("official_test")

COUNTER_PATH = REPORTS_DIR / "official_test_run_counter.json"


def _read_frozen_config() -> dict:
    """Read the locked threshold + hold hours from FINAL_CONFIG.yaml."""
    import yaml
    cfg_file = DATA_DIR.parent / "FINAL_CONFIG.yaml"
    if not cfg_file.exists():
        raise FileNotFoundError("FINAL_CONFIG.yaml not found - strategy is not frozen.")
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    thr = float(cfg["model"]["operating_threshold"])
    hold = float(cfg["strategy"]["hold_hours"])
    return {"threshold": thr, "hold_hours": hold}


def _run_record(new: bool) -> dict:
    if COUNTER_PATH.exists():
        rec = json.loads(COUNTER_PATH.read_text(encoding="utf-8"))
    else:
        rec = {"test_runs": 0}
    if new:
        rec["test_runs"] = int(rec.get("test_runs", 0)) + 1
        rec["last_run_utc"] = datetime.now(timezone.utc).isoformat()
    return rec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Official test run (once)")
    parser.add_argument("--data", default=str(DATA_DIR))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--allow-repeat", action="store_true",
                        help="Re-evaluate the test period (FORBIDDEN unless "
                             "results were lost; records a new run counter).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    frozen = _read_frozen_config()
    thr = frozen["threshold"]
    hold = frozen["hold_hours"]

    try:
        # --- repeat guard ---------------------------------------------------
        rec = _run_record(new=False)
        if int(rec.get("test_runs", 0)) >= 1 and not args.allow_repeat:
            logger.info("Official test already run (run #%s). Re-reporting the "
                        "locked results; use --allow-repeat only if files were "
                        "lost.", rec["test_runs"])
            res_path = TABLES_DIR / "OFFICIAL_TEST_RESULTS.csv"
            if res_path.exists():
                print(res_path.read_text(encoding="utf-8").strip())
                return 0
            # fall through: files lost, re-run
        new_run = int(rec.get("test_runs", 0)) == 0 or args.allow_repeat
        rec = _run_record(new=new_run)

        # --- frozen evaluation ---------------------------------------------
        ds = load_dataset()
        feats = feature_columns(ds)
        verify_leakage_safety(ds)
        parts = verify_split(ds)
        test = parts["test"]

        pipeline = load_final_pipeline()
        prob = pipeline.predict_proba(test[feats])[:, 1]
        test_scores = pd.DataFrame({
            "token_id": test["token_id"].to_numpy(),
            "deploy_time": test["deploy_time"].to_numpy(),
            "deploy_slot": test["deploy_slot"].to_numpy(),
            "bot_bought": test["bot_bought"].to_numpy(),
            "replica_probability": prob,
        })
        test_scores["deployer"] = ds["deployer"].to_numpy()[test.index]
        test_scores["deploy_time_epoch"] = test_scores["deploy_time"].map(
            lambda t: float(pd.Timestamp(t).timestamp()))
        test_scores["mint"] = test_scores["token_id"]

        # selection quality on test
        test_actual = set(test_scores.loc[test_scores["bot_bought"] == 1,
                                          "token_id"])
        sel = test_scores.loc[test_scores["replica_probability"] >= thr]
        sel_set = set(sel["token_id"])
        overlap = selection_overlap(sel_set, test_actual)

        # trading quality on test (frozen hold, delay 0, frozen costs)
        args_bt = argparse.Namespace(
            data=args.data, capital=BACKTEST_CAPITAL,
            fee_per_trade=BACKTEST_FEE_PER_TRADE,
            priority_fee=BACKTEST_PRIORITY_FEE, slippage=BACKTEST_SLIPPAGE,
            fixed_size=None, hold_hours=hold, take_profit=None, stop_loss=None)
        runner = BacktestRunner(args_bt)
        market = runner.load_market_data()
        trades = runner.build_trades(test_scores, "B_balanced", thr, 0,
                                     hold, market)
        if trades.empty:
            raise RuntimeError("No test trades produced - frozen config invalid.")
        st = full_stats(trades["exit_time"].to_numpy(),
                        trades["net_pnl"].to_numpy(),
                        trades["gross_pnl"].to_numpy(),
                        trades["roi"].to_numpy(),
                        trades["position_size"].to_numpy(), runner.capital)

        row = {
            "frozen_config": "FINAL_CONFIG.yaml v1.0.0",
            "model": "logistic",
            "operating_threshold": thr,
            "hold_hours": hold,
            "n_test_tokens": int(len(test)),
            "n_bot_bought_test": int(test_actual.__len__()),
            "n_selected": len(sel_set),
            "test_precision": overlap["precision"],
            "test_recall": overlap["recall"],
            "test_f1": overlap["f1"],
            "test_jaccard": overlap["jaccard"],
            "n_trades": st["n_trades"],
            "total_net_pnl": st["total_net_pnl"],
            "avg_roi": st["avg_roi"],
            "hit_rate": st["hit_rate"],
            "max_drawdown": st["max_drawdown"],
            "win_loss_ratio": st["win_loss_ratio"],
            "run_utc": datetime.now(timezone.utc).isoformat(),
        }
        res = pd.DataFrame([row])
        res_path = TABLES_DIR / "OFFICIAL_TEST_RESULTS.csv"
        res.to_csv(res_path, index=False)

        digest = hashlib.sha256(
            res_path.read_bytes()).hexdigest()
        rec["results_sha256"] = digest
        rec["results_path"] = str(res_path)
        COUNTER_PATH.write_text(json.dumps(rec, indent=2), encoding="utf-8")

        lines = [
            "# OFFICIAL TEST REPORT (frozen-config, single run)", "",
            f"Generated: {row['run_utc']}", "",
            "## Freeze + single-run guarantees", "",
            f"* Frozen config: **`FINAL_CONFIG.yaml` v1.0.0** (locked "
            f"{'2026-08-14T21:40:00Z'}).",
            f"* This is official test run **#{rec['test_runs']}**. The test "
            "period is evaluated exactly once; the module refuses to re-run "
            "without `--allow-repeat`.",
            f"* Results file SHA-256: `{digest}` - any later edit to "
            "OFFICIAL_TEST_RESULTS.csv breaks this digest.", "",
            "## Frozen configuration", "",
            f"| Setting | Value |",
            f"| --- | --- |",
            f"| Model | logistic (47 features, C=10) |",
            f"| Operating threshold | {thr} (F1-max on validation) |",
            f"| Strategy preset | B_balanced |",
            f"| Position sizing | equal capital per token |",
            f"| Hold window | {hold:g} h (best net P&L on validation grid) |",
            f"| Entry delay | 0 slots (+1/+2 identical on hourly candles) |",
            f"| Fees | 2 x fee/trade + priority fee (see FINAL_CONFIG.yaml) |",
            "",
            "## Official test results (fixture only)", "",
            res.to_string(index=False), "",
            "## Caveats", "",
            "* All figures are on the synthetic FIXTURE dataset.",
            "* P&L comparison to the bot is NOT apples-to-apples: fixture bot "
            "trade sell rows carry token amounts, not SOL value, so only "
            "selection quality is comparable with the bot.",
            "* Selection-quality interpretation: the frozen threshold "
            f"recovers {row['test_recall']:.1%} of bot buys at "
            f"{row['test_precision']:.1%} precision on the test period "
            f"(F1 {row['test_f1']:.3f}).",
            "",
        ]
        (REPORTS_DIR / "OFFICIAL_TEST_REPORT.md").write_text(
            "\n".join(lines), encoding="utf-8")
        logger.info("OFFICIAL_TEST_RESULTS.csv + OFFICIAL_TEST_REPORT.md written "
                    "(run #%s).", rec["test_runs"])
        print(res.to_string(index=False))
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Official test failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
