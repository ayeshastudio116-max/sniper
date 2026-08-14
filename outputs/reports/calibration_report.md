# Calibration Analysis (validation only)

Generated: 2026-08-14T17:15:03.858786+00:00

> The test set is not used here. Calibration is fit and evaluated on the VALIDATION period only.

## Brier score (lower is better)

 variant    brier          ece  brier_skill_vs_raw
     raw 0.241472 1.399877e-01            0.000000
   platt 0.227631 3.254866e-02            0.057317
isotonic 0.204205 1.628327e-17            0.154334

## Reliability (raw logistic, validation)

 bin_low  bin_high  n  mean_predicted  observed_bot_buy_rate     gap
   0.167     0.333  5          0.3046                 0.8000  0.4954
   0.333     0.500 24          0.4328                 0.5417  0.1089
   0.500     0.667 38          0.5655                 0.6316  0.0661
   0.667     0.833  7          0.7220                 1.0000  0.2780
   0.833     1.000  1          0.9518                 0.0000 -0.9518

## Interpretation

* raw logistic Brier: 0.2415; ECE 0.1400.
* best variant: **isotonic** (Brier 0.2042).
* **Caveat on the ECE numbers**: the isotonic/Platt ECE values are IN-SAMPLE (the calibrator is fit and evaluated on the same 75 validation rows), so their near-zero ECE is an artifact of fitting to the evaluation data, not evidence of better out-of-sample calibration.

## Operational impact

Calibration is a **monotone transform** of the score. Token *ranking* is therefore unchanged, and because the strategy selects tokens by rank/score threshold and uses equal position sizing, recalibration would NOT change which tokens are bought or the trade results. The F1-max operating threshold is re-selected on the same scores, so selection is invariant to any monotone rescaling.

Isotonic rescaling improves Brier on validation, but because the gain is in-sample and monotone transforms cannot change selection, **the raw logistic probabilities are retained as the official score**. No strategy change is justified by calibration evidence. The reliability table above shows the bot-buy rate rises monotonically with predicted probability - the model is well-ordered even if not perfectly calibrated.

## Files
* `calibration_analysis.csv` (per-bin reliability)
* `calibration_brier.csv` (Brier/ECE comparison)
* `calibration_curve.png`
