# Part 1 - Behavioral Analysis of the Target Bot

Generated: 2026-08-14T17:14:54.983414+00:00

Target wallet: `5brv79eFZ2rGprXNvqgVJBkBptkkw8GJX1XydJyZLyAr`

> Every statistic is computed from the supplied bot-trade and deployment records. P&L is estimated from candle prices when trade-level SOL proceeds are unavailable; the basis is reported in `pnl_statistics.csv`.

## Figures

* `figures/behavioral/entry_latency_histogram.png`
* `figures/behavioral/entry_size_distribution.png`
* `figures/behavioral/equity_curve.png`
* `figures/behavioral/hold_time_distribution.png`
* `figures/behavioral/pnl_distribution.png`
* `figures/behavioral/sells_per_token.png`
* `figures/behavioral/win_loss_comparison.png`
* `figures/behavioral/zero_block_vs_delayed.png`
## Limitations

* P&L uses candle prices at first-sell time (hourly resolution in the fixture).
* Open positions are excluded from realized P&L.
* Same-bundle entries are inferred from same-transaction entries; no explicit bundle metadata is available.
* Burn usage is not identifiable from the provided columns.