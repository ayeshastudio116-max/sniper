# REAL_DATA_BLOCKER - Real competition data is required before submission

Generated: 2026-08-14

> **This report exists because the actual competition dataset was NOT found.**
> It does not fabricate results, does not convert fixture data into "real"
> data, and does not claim the replica beats the competitor on real data.
> Fixture results are clearly separated from the real-data pipeline below.

## 1. Real dataset not found

A complete search of the project and environment (see
`outputs/reports/DATA_SOURCE_AUDIT.md`) found **no real competition data**:

- The only data present is the **synthetic fixture** in `data/` (4 parquet
  files, ~550 KB): 500 deployments, 462 bot trades, 12,000 hourly candles,
  500 metadata rows over 2025-06-01..2025-06-29.
- No Kaggle credentials (`~/.kaggle/kaggle.json` absent; `KAGGLE_USERNAME` /
  `KAGGLE_KEY` unset), no `kaggle` CLI, no Kaggle input directories, no
  database/SQLite files, and no other datasets on the machine.

## 2. OFFICIAL RESULT = NOT VALID FOR REAL COMPETITION DATA

The current `OFFICIAL_TEST_RESULTS.csv` (F1 0.6731, recall 0.8537, precision
0.5556, Jaccard 0.5072, 63 trades, net P&L 1,487.91 SOL) is computed entirely
from fixture-derived artifacts. Dependency chain:

```
data/deployments.parquet + bot_trades.parquet + mcap_candles.parquet
  + token_metadata.parquet            (SYNTHETIC FIXTURE)
  -> src.data_audit                  (dataset inventory)
  -> src.feature_engineering         (model_dataset.parquet, token_feature_base.parquet,
                                      feature_catalog.csv, feature_timestamp_audit.csv)
  -> src.modeling                    (final_pipeline.joblib, model_comparison.csv)
  -> src.backtest                    (replica_trades.parquet, replica_performance.csv,
                                      equity/drawdown figures, entry_delay_sensitivity.csv)
  -> src.behavioral_analysis         (bot statistics + figures)
  -> src.leakage_checks              (leakage_audit.csv / .md)
  -> src.generate_reports            (FINAL_AUDIT.md, reports)
  -> src.official_test               (OFFICIAL_TEST_RESULTS.csv,
                                      OFFICIAL_TEST_REPORT.md, run counter)
  -> src.scorecard / src.win_loss / src.final_submission_check
```

`src.official_test` loads `model_dataset.parquet` (built from `data/`) and
`mcap_candles.parquet` for the backtest, so the official result inherits the
fixture end-to-end:

**OFFICIAL RESULT = NOT VALID FOR REAL COMPETITION DATA.**

## 3. Exact data required

The real competition dataset (Kaggle: `solana-sniper-bot-reverse-engineering`)
must be placed in `data/` so the pipeline finds it. Expected files and schema
(column discovery is data-driven, but these columns are required by the
pipeline; see `DATA_DICTIONARY.md` and `tests/test_data.py`):

| File | Required columns | Notes |
| --- | --- | --- |
| `data/deployments.parquet` (or .csv) | `mint`, `deployer`, `deploy_time`, `deploy_slot`, `tx_index`, `signature`, `dev_buy_amount`, `fee`, `priority_fee`, `bundle`, `name`, `symbol` | deployment transaction; `deploy_time` is `t_decision` |
| `data/bot_trades.parquet` (or .csv) | `signature`, `wallet`, `mint`, `slot`, `timestamp`, `tx_index`, `side`, `amount`, `sol_spent`, `fee` | target-wallet trades (buys + sells) |
| `data/mcap_candles.parquet` (or .csv) | `mint`, `time`, `price`, `mcap` | hourly (or finer) price candles per token |
| `data/token_metadata.parquet` (or .csv) | `mint`, `name`, `symbol`, `website`, `twitter`, `telegram`, `image` | token metadata |

Real-data scale expected (from the competition description):
`bot_bought` ~16,000 and `not_bought` ~5,000,000 (see `src/config.py`
`expectations`). A real dataset is several orders of magnitude larger than the
fixture.

## 4. Pipeline stages already ready

- **Schema-agnostic loading**: `src/data_loader.py` discovers columns
  data-driven; `tests/test_data.py` re-validates the schema when the real
  files replace the fixture.
- **t_decision / leakage machinery**: `src/validation.py`
  (`assert_all_before_or_at`, `filter_before_or_at`,
  `verify_deployer_history_truncation`, `FeatureTimeGuard`) and
  `src/leakage_checks.py` run on whatever data is in `data/`.
- **Feature engineering** (`src/feature_engineering.py`), **modeling**
  (`src/modeling.py`), **backtest** (`src/backtest.py`), **behavioral
  analysis** (`src/behavioral_analysis.py`), **reports**
  (`src/generate_reports.py`), **scorecard / win-loss / final check** are all
  data-driven and will process the real data as-is.
- **Official-test single-run guard**: `src/official_test.py` records a run
  counter + SHA-256 and refuses a second run, so the real-data official test
  can be executed exactly once.
- **Reproducibility**: `scripts/reproducibility_test.py` verifies
  byte-identical outputs; `scripts/build_notebook.py` executes the notebook.

## 5. Exact command/process needed once the real data is supplied

1. Obtain the dataset via `python scripts/download_kaggle_data.py`
   (requires `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`), or
   download from the Kaggle competition page and place the files into `data/`.
2. Sanity-check schema: `python -m src.data_audit --data data` and
   `python -m pytest tests -q` (the fixture tests re-validate the real files).
3. Run the pipeline in order:
   ```
   python -m src.data_audit
   python -m src.feature_engineering
   python -m src.modeling
   python -m src.backtest
   python -m src.behavioral_analysis
   python -m src.leakage_checks
   python -m src.generate_reports
   python -m src.calibration
   python -m src.strategy_optimization
   ```
4. Freeze the real-data configuration (the same methodology: logistic, 47
   pre-decision features, validation F1-max threshold selection - no method
   changes to chase numbers).
5. Run the official real-data test exactly once:
   ```
   python -m src.official_test
   ```
   Save `outputs/tables/OFFICIAL_REAL_DATA_RESULTS.csv` and
   `outputs/reports/OFFICIAL_REAL_DATA_REPORT.md` from its output.
6. Final checks: `python -m src.scorecard`, `python -m src.win_loss`,
   `python -m src.final_submission_check`, then `python scripts/build_notebook.py`.

## Status

REAL DATA PIPELINE: **BLOCKED** (real competition data not present)
OFFICIAL REAL-DATA TEST: **NOT RUN**
FINAL STATUS: **REAL DATA REQUIRED BEFORE SUBMISSION**
