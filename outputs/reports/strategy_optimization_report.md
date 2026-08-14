# Strategy Optimization - Candidate vs Baseline (validation only)

Generated: 2026-08-14T17:15:08.741271+00:00

> The TEST period is never used here. All comparisons are on the 75-token validation period.

## Candidates tested

| Candidate | Definition |
| --- | --- |
| `B_balanced_baseline` | B_balanced baseline |
| `threshold_0.35` | threshold 0.35 |
| `threshold_0.50` | threshold 0.50 |
| `threshold_0.60` | threshold 0.60 |
| `threshold_0.70` | threshold 0.70 |
| `deployer_prior_ge1` | baseline + deployer has prior deploys |
| `has_twitter` | baseline + has Twitter/X |
| `combo_prior_twitter` | baseline + prior deploys + Twitter |
| `floor05_prior` | score >= 0.5 + prior deploys |

## Selection quality (validation)

          candidate  n_selected  selection_precision  selection_recall  selection_f1
B_balanced_baseline          59             0.711864          0.875000      0.785047
     threshold_0.35          68             0.647059          0.916667      0.758621
     threshold_0.50          46             0.673913          0.645833      0.659574
     threshold_0.60          18             0.722222          0.270833      0.393939
     threshold_0.70           5             0.800000          0.083333      0.150943
 deployer_prior_ge1          59             0.711864          0.875000      0.785047
        has_twitter          59             0.711864          0.875000      0.785047
combo_prior_twitter          59             0.711864          0.875000      0.785047
      floor05_prior          46             0.673913          0.645833      0.659574

## Trading quality (validation, 0-slot entry, 12h hold)

          candidate  delay0_n_trades  delay0_net_pnl  delay0_avg_roi  delay0_hit_rate  delay0_max_drawdown  delay1_net_pnl  delay2_net_pnl
B_balanced_baseline               59     1989.304465        1.989304         0.661017           -55.233392     1989.304465     1989.304465
     threshold_0.35               59     1989.304465        1.989304         0.661017           -55.233392     1989.304465     1989.304465
     threshold_0.50               46     1883.446308        1.883446         0.673913           -42.903696     1883.446308     1883.446308
     threshold_0.60               18     1676.075714        1.676076         0.777778           -85.192640     1676.075714     1676.075714
     threshold_0.70                5     2657.507606        2.657508         0.800000           -88.914954     2657.507606     2657.507606
 deployer_prior_ge1               59     1989.304465        1.989304         0.661017           -55.233392     1989.304465     1989.304465
        has_twitter               59     1989.304465        1.989304         0.661017           -55.233392     1989.304465     1989.304465
combo_prior_twitter               59     1989.304465        1.989304         0.661017           -55.233392     1989.304465     1989.304465
      floor05_prior               46     1883.446308        1.883446         0.673913           -42.903696     1883.446308     1883.446308

## Adoption decision

**NONE**

No candidate improved F1 by >0.03, net P&L, trade count and delay robustness simultaneously on validation. Baseline B_balanced is retained.

## Interpretation

The baseline `B_balanced` (Phase-3 F1-max threshold, equal sizing, 12h hold) is retained: no candidate improved F1, P&L, trade-count and delay robustness simultaneously on the small validation set. Given only 75 validation rows, adopting a filter tuned to this subset would risk overfitting exactly the failure mode the evaluation is designed to avoid.

### Why the metadata filters selected the same tokens as baseline

`has_twitter == 1` for **all 75** validation tokens, and `deployer_previous_deploy_count >= 1` for **all 75** (minimum observed value is 1). These gates therefore do not discriminate on the validation period; the filtered candidate sets are identical to the baseline set and their metrics match exactly. This is a property of the fixture data, not a bug in the filtering logic.

### Why delay1/delay2 P&L equals delay0

The fixture market-cap candles are hourly. Entry delays of 0.4/0.8 seconds land inside the same hourly candle as the decision, so the entry price lookup returns the same price and the trades are identical. This is the documented hourly-candle resolution limit already noted in `entry_delay_sensitivity.csv`; it is not evidence that entry speed is irrelevant on live data.

### Note on `threshold_0.70`

Highest validation P&L (2657.5) but only 5 trades and selection F1 0.151 (recall 0.083). Rejected by the pre-registered rule: trade count below 50% of baseline and F1 gain not met. A 5-trade validation result is statistically meaningless.

## Files
* `strategy_candidates.csv`
* `final_strategy_decision.csv`
* `calibration_report.md` (scores are monotone; calibration is a no-op for selection)
