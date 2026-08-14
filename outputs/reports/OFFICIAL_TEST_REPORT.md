# OFFICIAL TEST REPORT (frozen-config, single run)

Generated: 2026-08-14T16:40:10.556573+00:00

## Freeze + single-run guarantees

* Frozen config: **`FINAL_CONFIG.yaml` v1.0.0** (locked 2026-08-14T21:40:00Z).
* This is official test run **#1**. The test period is evaluated exactly once; the module refuses to re-run without `--allow-repeat`.
* Results file SHA-256: `613881b2f83417b8269feeab8835a21fa9d86aa6cbec9bddc2fc48aaf75c541b` - any later edit to OFFICIAL_TEST_RESULTS.csv breaks this digest.

## Frozen configuration

| Setting | Value |
| --- | --- |
| Model | logistic (47 features, C=10) |
| Operating threshold | 0.4275 (F1-max on validation) |
| Strategy preset | B_balanced |
| Position sizing | equal capital per token |
| Hold window | 12 h (best net P&L on validation grid) |
| Entry delay | 0 slots (+1/+2 identical on hourly candles) |
| Fees | 2 x fee/trade + priority fee (see FINAL_CONFIG.yaml) |

## Official test results (fixture only)

           frozen_config    model  operating_threshold  hold_hours  n_test_tokens  n_bot_bought_test  n_selected  test_precision  test_recall  test_f1  test_jaccard  n_trades  total_net_pnl  avg_roi  hit_rate  max_drawdown  win_loss_ratio                          run_utc
FINAL_CONFIG.yaml v1.0.0 logistic               0.4275        12.0             75                 41          63        0.555556     0.853659 0.673077      0.507246        63    1487.912882 1.487913  0.539683    -34.575982        6.894948 2026-08-14T16:40:10.556573+00:00

## Caveats

* All figures are on the synthetic FIXTURE dataset.
* P&L comparison to the bot is NOT apples-to-apples: fixture bot trade sell rows carry token amounts, not SOL value, so only selection quality is comparable with the bot.
* Selection-quality interpretation: the frozen threshold recovers 85.4% of bot buys at 55.6% precision on the test period (F1 0.673).
