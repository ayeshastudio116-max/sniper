# Solana Sniper Bot - Reverse-Engineering & Replica

Kaggle-style competition project: reverse-engineer the token-selection
behavior of a known Solana "sniper bot" wallet, then build and backtest an
**independent replica** strategy with strict, verifiable leak control.

> **Fixture disclaimer**: this run executes on a synthetic fixture in `data/`
> (the real competition data could not be downloaded - no credentials).
> Every result in `outputs/` and the top-level audit files is a **fixture
> smoke test**, not a real-data result. Use `scripts/download_kaggle_data.py`
> once the dataset is accessible, then re-run the pipeline.

## DATA STATUS - READ BEFORE REPORTING ANY NUMBER

* **DATA MODE: FIXTURE.** The `data/` directory contains only the synthetic
  fixture (500 deployments / 462 trades / 12,000 hourly candles / 500
  metadata rows, 2025-06-01..2025-06-29). See
  `outputs/reports/DATA_SOURCE_AUDIT.md`.
* **No real competition data exists in this project or environment** (no
  Kaggle credentials/CLI, no input directories). See
  `outputs/reports/REAL_DATA_BLOCKER.md`.
* **`OFFICIAL_TEST_RESULTS.csv` is NOT valid for the real competition.** It is
  derived end-to-end from the fixture
  (`fixture -> features -> model -> strategy -> backtest -> official results`).
  The official real-data test has **NOT** been run.
* **FINAL STATUS: REAL DATA REQUIRED BEFORE SUBMISSION.** Until the real files
  replace `data/` and the pipeline is re-run exactly as documented in the
  blocker report, no result in this repository may be presented as a real
  competition result.

## Pipeline

```
python -m src.data_audit            # data inventory, t_decision, target bot
python -m src.feature_engineering   # 47 pre-decision features + labels + audit
python -m src.modeling              # model family comparison -> final model
python -m src.backtest              # replica + competitor comparison
python -m src.behavioral_analysis   # Part-1 behavioral statistics/figures
python -m src.leakage_checks        # final leakage audit (gates submission)
python -m src.generate_reports      # final reports + FINAL_AUDIT.md
python -m src.calibration           # validation-only calibration check
python -m src.strategy_optimization # validation-only candidate tests
python -m src.official_test         # single frozen-config test run
python -m src.scorecard             # final strategy scorecard
python -m src.win_loss              # win/loss analysis (honest verdict)
python -m src.final_submission_check  # final package status (PASS/FAIL)
python -m pytest tests -q           # 84 tests
```

All steps write artifacts under `outputs/` and read shared settings from
`CONFIG.yaml` (`src/config.py`). Re-running any stage reproduces
byte-identical outputs (see `outputs/reports/clean_run_report.md`).

The submission notebook is rebuilt and executed end-to-end with:

```
python scripts/build_notebook.py   # rebuilds + executes notebooks/competition_solution.ipynb
python scripts/generate_cover.py   # renders outputs/figures/cover.png (1600x1000)
python scripts/reproducibility_test.py  # snapshots + re-runs pipeline, verifies byte-identity
```

## Deliverables

| Asset | Location |
| --- | --- |
| Kaggle writeup (< 3000 words) | `outputs/reports/kaggle_writeup.md` |
| Submission notebook (executed) | `notebooks/competition_solution.ipynb` |
| Media gallery (10 figures) | `MEDIA_GALLERY.md` |
| Cover image | `outputs/figures/cover.png` |
| Cover design spec | `outputs/reports/cover_design.md` |
| Final submission check | `FINAL_SUBMISSION_CHECK.md` |
| Submission package | `submission_package/` (+ `submission_package.zip`) |
| Leakage audit | `FINAL_LEAKAGE_AUDIT.md` |
| Final results & verdict | `FINAL_AUDIT.md` |
| Bug audit | `FINAL_BUG_AUDIT.md` |
| Behavioral analysis | `outputs/reports/behavioral_analysis.md` + figures |
| Model report | `outputs/reports/modeling_report.md` |
| Backtest report | `outputs/reports/backtest_report.md` |
| Missed opportunities / weaknesses | `outputs/reports/missed_opportunities.md`, `competitor_weaknesses.md` |
| Strategy card | `outputs/reports/strategy_card.md` |
| Feature dictionary | `outputs/tables/feature_dictionary.csv` |
| Data docs | `DATA_DICTIONARY.md`, `DATA_PROFILE.md` |
| Frozen config | `FINAL_CONFIG.yaml` |
| Official test | `outputs/tables/OFFICIAL_TEST_RESULTS.csv`, `outputs/reports/OFFICIAL_TEST_REPORT.md` |
| Scorecard | `outputs/tables/final_strategy_scorecard.csv` |
| Edge analysis | `our_edge.md` |
| Strategy explanation | `final_strategy_explanation.md` |
| Rubric coverage | `RUBRIC_COVERAGE.md` |
| Win/loss | `outputs/reports/win_loss_analysis.md` |

## Key design rules

* `t_decision = deploy_time` (slot = `deploy_slot`); zero-block = same slot.
* Every feature is computable at/before `t_decision`; violations **FAIL** the
  leakage audit, never warn. The notebook demonstrates this live on the raw
  deployments table.
* Chronological 70/15/15 split - no random splits; test used once.
* All P&L is candle-based (fixture sell rows carry `sol_spent = 0`).
* Generated reports use paths relative to the project root (no
  machine-specific absolute paths), so the repository is portable and
  public-ready.

## Reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data_audit
python -m src.feature_engineering
python -m src.modeling
python -m src.backtest
python -m src.behavioral_analysis
python -m src.leakage_checks
python -m src.generate_reports
python -m pytest tests -q
```

Python 3.11+; versions in `requirements.txt`.
