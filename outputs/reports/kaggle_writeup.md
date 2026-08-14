# Reverse-Engineering the Solana Sniper Bot

Understanding how the target wallet picks tokens, and whether an independent
replica built on pre-decision features can pick the same ones.

*This is a fixture run. The real competition dataset was not available in the
environment where this project was built, so every number below comes from the
synthetic fixture in `data/`. Nothing here is an official competition result.
Before any of this can be presented as a real finding, the actual files need to
replace `data/` and the whole pipeline re-run (see
`outputs/reports/REAL_DATA_BLOCKER.md`).*

## Part 1 - Behavioral Analysis

The target wallet `5brv79eFZ2rGprXNvqgVJBkBptkkw8GJX1XydJyZLyAr` bought 307 of
the deployed tokens over 2025-06-01..2025-06-29. I matched every buy to a
deployment and worked out the numbers below.

### Entry size

Position size is remarkably stable. Mean 0.7881 SOL, median 0.8036, std 0.4154,
with quartiles at 0.4284 and 1.1533. Most entries sit close to 0.8 SOL, so the
bot is not varying its size much token to token.

### Latency

151 of the 307 entries (49.2%) landed in the same slot as the deployment itself
- a genuine zero-block snipe. Another 60 came one slot later and 96 later
still. In slots the median latency is 1.0 (mean 1.77, max 12); in wall-clock
seconds the median is 0.0 and the mean 0.47. For half the tokens the bot was
in before a second had passed.

Looking inside the deployment block, 37 buys (12.1%) were in the same
transaction as the deploy itself, which is the closest thing to a bundled
zero-block entry we can infer without bundle metadata. 35 came in the next
transaction of the block and 79 later in the block.

### Holding and exits

155 of the 307 tokens were eventually sold and 152 never were. Median time to
first sell is 1,073 seconds, roughly 18 minutes. The wallet sold each token
about once (mean 1.0 sells per token) and every exit we found was a single
full exit - there were no partial sells. The fixture has no burn flag, so I
couldn't confirm whether any tokens were burned.

### Hit rate and P&L

This is where the fixture gets in the way. The bot's sell rows have
`sol_spent = 0` and carry token quantity in `amount`, not SOL value, so a true
per-trade P&L can't be reconstructed from its own records. I report candle-based
estimates in `behavioral_analysis.md` and say so explicitly. That's a data
limitation, not a decision to skip the numbers.

## Part 2 - Reverse Engineering

**t_decision.** The moment the bot has to decide is the deployment timestamp
(`deployments.deploy_time`); a zero-block entry is the same slot. Every feature
must be computable at or before that instant, or it leaks.

**Features.** I built 47 features from deployer history (strictly prior
deployments only), the deployment transaction, token metadata, name and ticker
reuse, wallet age, and timing. The full list is in `feature_catalog.csv`.

**Leakage control.** Rather than trusting myself, every feature is audited
against `t_decision` in `feature_timestamp_audit.csv`, and the final audit in
`FINAL_LEAKAGE_AUDIT.md` is a hard gate - the pipeline fails loudly if anything
post-decision slips in. The notebook re-derives one deployer-history feature
from the raw deployments table live and shows that a naive version that includes
the decision row itself trips the guard.

**Split.** Chronological 70/15/15: train 350, validation 75, test 75. The test
set was touched exactly once, at the end.

**Class imbalance.** The task description says roughly 16K bought tokens against
about 5M not bought, so real positives sit around 0.3%. The fixture I had to
work with is not representative - 61.4% of its 500 tokens are positives. I used
class-balanced logistic weights and judged the model with PR-AUC plus
precision/recall/F1 at an operating point rather than accuracy, which is the
honest way to handle a task this skewed.

**Model.** Logistic regression with balanced class weights, picked on
validation PR-AUC. On the held-out test: PR-AUC 0.5905, precision 0.5556,
recall 0.8537, F1 0.6731.

**Most important features** (validation permutation importance, with direction):

| # | Feature | Group | Direction | Importance |
| --- | --- | --- | --- | ---: |
| 1 | name_previous_uses_global | historical_metadata | positive | 0.0917 |
| 2 | name_word_count | historical_metadata | positive | 0.0281 |
| 3 | deploy_tx_index | deployment_transaction | negative | 0.0274 |
| 4 | deployer_days_active | deployer_history | positive | 0.0229 |
| 5 | deploy_hour | temporal | positive | 0.0205 |
| 6 | deployer_first_deploy_age_s | deployer_history | positive | 0.0147 |
| 7 | name_length | historical_metadata | positive | 0.0138 |
| 8 | deploy_dayofweek | temporal | positive | 0.0123 |
| 9 | ticker_previous_uses_same_deployer | historical_metadata | negative | 0.0111 |
| 10 | deployer_time_since_previous_deploy_s | deployer_history | positive | 0.0104 |

Reading that table in plain language, the bot's behavior looks roughly like
this (associations from the model, not confirmed internals):

1. **Name reuse.** A name that many earlier tokens already used is bought more
   often. This is by far the strongest signal.
2. **Name style.** Longer, multi-word names are bought more often.
3. **Block position.** Deployments whose transaction sits early in the block are
   bought more often - consistent with a bot watching fresh transactions.
4. **Deployer seniority.** More experienced deployers (more active days, older
   wallets, longer gaps since their last launch) get bought more often.
5. **Timing.** Deployment hour and day of week are associated with the decision.
6. **Ticker recycling.** A deployer reusing their own ticker is bought less.

The per-feature detail with confidence levels is in
`hypothesized_bot_rules.md`.

## Part 3 - Replica Strategy

The replica uses the same logistic, scores tokens at threshold 0.4275
(validation F1-max) under strategy `B_balanced`: equal position sizing, a
fixed 12-hour hold, and modeled costs - 0.1 bps fee, 5 bps priority fee and
0.5% slippage.

### Entry feasibility

The competitor only reached same-transaction entries on 37 of 307 tokens
(12.1%). For the replica's zero-block entry I measured how many of the bot's
entries fall within a given slot delay:

| Scenario | Entries achievable | Unachievable |
| --- | ---: | ---: |
| 0-slot delay | 151 | 156 |
| 1-slot delay | 211 | 96 |
| 2-slot delay | 248 | 59 |

Entries are priced at the deployment-hour candle. The fixture only has hourly
price data, so there is no per-trade execution price to work with.

### Entry-delay sensitivity (0/1/2 slots)

| Delay | Trades | Hit rate | Avg ROI | Net P&L | Max DD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 slot(s) | 63 | 54.0% | 1.4879 | 1,487.91 | -34.58 |
| 1 slot(s) | 63 | 54.0% | 1.4879 | 1,487.91 | -34.58 |
| 2 slot(s) | 63 | 54.0% | 1.4879 | 1,487.91 | -34.58 |

The three rows are identical, which is not proof that the strategy ignores
latency. It means the hourly candles can't tell a 0-slot entry from a 2-slot
one - both land on the same candle. I'm treating the delay test as unresolved
rather than claiming robustness; it needs slot-level pricing to answer
properly.

## Comparison with the competitor

One warning before the tables: the two P&L figures are computed on different
bases and are not apples to apples. The competitor's P&L comes from fixture
trade rows whose sell side carries token quantity, not SOL value. The only axis
that is directly comparable is selection quality.

### Selection quality (directly comparable)

| Metric | Competitor | Replica |
| --- | ---: | ---: |
| Closed trades | 19 | 63 |
| Selection overlap | - | 50.7% (Jaccard) |
| Selection recall | - | 0.8537 |
| Selection precision | - | 0.5556 |

### P&L, on each side's own basis (not comparable)

| Metric | Competitor | Replica |
| --- | ---: | ---: |
| Hit rate | 78.9% | 54.0% |
| Avg ROI | 0.5786 | 1.4879 |
| Total P&L | 10.878 | 1,487.91 |
| Max DD | -9.33 | -34.58 |

## Ideas for improvement

* Fit on the real ~16K/5M dataset and re-pick the threshold on validation only.
* Add wallet-link features (shared funding, prior co-deployments). They are
  named in the task but not derivable from the fixture.
* Resolve the 0/1/2-slot question with slot-level price data and model bundle
  inclusion (priority-fee bidding) so same-transaction entries can actually be
  tested.
* Replace the fixed 12h hold with data-driven exits - migration detection or
  trailing stops - once real bonding-curve data is available.

## Conclusion

Selection quality was demonstrated; the P&L comparison was not conclusive. On
the held-out test the replica's candle-based P&L was 1,487.91 versus the
competitor's own-basis 10.878, but those numbers can't be compared directly -
the competitor figure is derived from fixture rows that don't carry SOL value,
so the only fair comparison is selection quality (Jaccard 0.507, recall 0.854,
precision 0.556). Everything here is fixture-only and will change when real
data is available.

## Limitations

* Synthetic fixture only; every number above is fixture-based and should be
  regenerated on the real dataset before being reported as a result.
* Hourly candles cannot resolve sub-hour entry and exit timing.
* The 12h exit is a modeling choice; fees and slippage are modeled assumptions.
* The decision rules are associations from the model, not confirmed bot
  internals.
