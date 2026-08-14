# Hypothesized Bot Selection Rules

> Hypotheses reconstructed from the Phase-3 model. They describe what the model associates with a higher predicted probability of a bot purchase. They are NOT confirmed facts about the bot. Wording uses associations, never causation.

## Rule 1
**Evidence:** rank 1 of 10 by validation PR-AUC permutation importance (drop 0.0917).
**Feature:** `name_previous_uses_global`
**Direction:** positive association
**Interpretation:** How often the name was used across all tokens before. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Medium

## Rule 2
**Evidence:** rank 2 of 10 by validation PR-AUC permutation importance (drop 0.0281).
**Feature:** `name_word_count`
**Direction:** positive association
**Interpretation:** Number of words in the token name. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Medium

## Rule 3
**Evidence:** rank 3 of 10 by validation PR-AUC permutation importance (drop 0.0274).
**Feature:** `deploy_tx_index`
**Direction:** negative association
**Interpretation:** Index of the deployment transaction in its block. Higher values are associated with a lower model-predicted probability of a bot purchase.
**Confidence:** High

## Rule 4
**Evidence:** rank 4 of 10 by validation PR-AUC permutation importance (drop 0.0229).
**Feature:** `deployer_days_active`
**Direction:** positive association
**Interpretation:** Days between the deployer's first and current launch. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Medium

## Rule 5
**Evidence:** rank 5 of 10 by validation PR-AUC permutation importance (drop 0.0205).
**Feature:** `deploy_hour`
**Direction:** positive association
**Interpretation:** Hour of day of the deployment. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Medium

## Rule 6
**Evidence:** rank 6 of 10 by validation PR-AUC permutation importance (drop 0.0147).
**Feature:** `deployer_first_deploy_age_s`
**Direction:** positive association
**Interpretation:** Age of the deployer wallet at deployment. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Medium

## Rule 7
**Evidence:** rank 7 of 10 by validation PR-AUC permutation importance (drop 0.0138).
**Feature:** `name_length`
**Direction:** positive association
**Interpretation:** Length of the token name. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Low

## Rule 8
**Evidence:** rank 8 of 10 by validation PR-AUC permutation importance (drop 0.0123).
**Feature:** `deploy_dayofweek`
**Direction:** positive association
**Interpretation:** Day of week of the deployment. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Low

## Rule 9
**Evidence:** rank 9 of 10 by validation PR-AUC permutation importance (drop 0.0111).
**Feature:** `ticker_previous_uses_same_deployer`
**Direction:** negative association
**Interpretation:** How often this deployer reused the ticker before. Higher values are associated with a lower model-predicted probability of a bot purchase.
**Confidence:** Low

## Rule 10
**Evidence:** rank 10 of 10 by validation PR-AUC permutation importance (drop 0.0104).
**Feature:** `deployer_time_since_previous_deploy_s`
**Direction:** positive association
**Interpretation:** Time since the deployer's prior launch. Higher values are associated with a greater model-predicted probability of a bot purchase.
**Confidence:** Low


## Notes

* Same-sign across train/validation/test strengthens confidence.
* Rules below the top 3 are speculative and used only for direction.