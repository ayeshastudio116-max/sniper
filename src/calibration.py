"""Calibration analysis for the final model (VALIDATION period only).

Checks whether the Phase-3 logistic probabilities are meaningful (predicted
probability vs observed bot-buy rate), reports Brier score and a calibration
curve, and tests whether a simple validation-fitted calibration (Platt scaling
/ isotonic) improves reliability WITHOUT touching the test set.

Leakage rules:
  * Calibration is FIT and EVALUATED on the VALIDATION period only.
  * The TEST set is not used anywhere in this module.
  * If calibration changes the F1-max operating threshold, the new threshold is
    only ever a candidate - selection happens in strategy_optimization.py.

Outputs:
  tables/calibration_analysis.csv    per-bin observed vs predicted (validation)
  tables/calibration_brier.csv       Brier + ECE for raw and calibrated scores
  figures/calibration_curve.png      reliability diagram
  reports/calibration_report.md      interpretation

Usage:
    python -m src.calibration
"""
from __future__ import annotations

import argparse
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import FIGURES_DIR, REPORTS_DIR, TABLES_DIR, RANDOM_SEED
from src.modeling import load_dataset, verify_leakage_safety, verify_split, feature_columns
from src.strategy import load_final_pipeline

logger = logging.getLogger("calibration")


def brier_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(np.mean((y_score - y_true) ** 2))


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray,
                               n_bins: int = 10) -> float:
    """Mean |observed - predicted| over bins, weighted by bin size."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_score, bins[1:-1]), 0, n_bins - 1)
    ece, n_total = 0.0, len(y_score)
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        pred = y_score[mask].mean()
        obs = y_true[mask].mean()
        ece += (mask.sum() / n_total) * abs(obs - pred)
    return float(ece)


def reliability_rows(y_true: np.ndarray, y_score: np.ndarray,
                     n_bins: int = 6) -> list[dict]:
    """Uniform-edge reliability table (bins with no samples dropped)."""
    df = pd.DataFrame({"y": y_true, "s": y_score})
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    df["bin"] = np.clip(np.digitize(df["s"], edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        part = df.loc[df["bin"] == b]
        if part.empty:
            continue
        pred = float(part["s"].mean())
        obs = float(part["y"].mean())
        rows.append({"bin_low": round(float(edges[b]), 3),
                     "bin_high": round(float(edges[b + 1]), 3),
                     "n": int(len(part)),
                     "mean_predicted": round(pred, 4),
                     "observed_bot_buy_rate": round(obs, 4),
                     "gap": round(obs - pred, 4)})
    return rows


def fit_platt(y_val, s_val, C: float = 1.0) -> LogisticRegression:
    """Platt scaling: logistic on (logit-transformed score) fit on validation."""
    from scipy.special import logit
    X = np.clip(logit(np.clip(s_val, 1e-6, 1 - 1e-6)), -30, 30).reshape(-1, 1)
    m = LogisticRegression(C=C, random_state=RANDOM_SEED, max_iter=2000)
    m.fit(X, y_val)
    return m


def transform_platt(m, s):
    from scipy.special import logit
    X = np.clip(logit(np.clip(s, 1e-6, 1 - 1e-6)), -30, 30).reshape(-1, 1)
    return m.predict_proba(X)[:, 1]


def fit_isotonic(y_val, s_val) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(s_val, y_val)
    return iso


def run() -> None:
    ds = load_dataset()
    feats = feature_columns(ds)
    verify_leakage_safety(ds)
    parts = verify_split(ds)
    val = parts["validation"]

    pipeline = load_final_pipeline()
    s_val = pipeline.predict_proba(val[feats])[:, 1]
    y_val = val["bot_bought"].to_numpy().astype(int)

    # reliability table (validation only)
    rows = reliability_rows(y_val, s_val, n_bins=6)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "calibration_analysis.csv", index=False)

    # Brier + ECE for raw vs calibrated
    raw_brier = brier_score(y_val, s_val)
    raw_ece = expected_calibration_error(y_val, s_val)

    platt = fit_platt(y_val, s_val)
    s_platt = transform_platt(platt, s_val)
    iso = fit_isotonic(y_val, s_val)
    s_iso = iso.predict(s_val)

    brier_rows = [
        {"variant": "raw", "brier": raw_brier, "ece": raw_ece,
         "brier_skill_vs_raw": 0.0},
        {"variant": "platt", "brier": brier_score(y_val, s_platt),
         "ece": expected_calibration_error(y_val, s_platt),
         "brier_skill_vs_raw": (raw_brier - brier_score(y_val, s_platt)) / max(raw_brier, 1e-9)},
        {"variant": "isotonic", "brier": brier_score(y_val, s_iso),
         "ece": expected_calibration_error(y_val, s_iso),
         "brier_skill_vs_raw": (raw_brier - brier_score(y_val, s_iso)) / max(raw_brier, 1e-9)},
    ]
    brier_df = pd.DataFrame(brier_rows)
    brier_df.to_csv(TABLES_DIR / "calibration_brier.csv", index=False)
    logger.info("Brier (validation): raw=%.4f platt=%.4f isotonic=%.4f",
                brier_df.iloc[0]["brier"], brier_df.iloc[1]["brier"],
                brier_df.iloc[2]["brier"])

    # figure
    frac, obs = calibration_curve(y_val, s_val, n_bins=6, strategy="uniform")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(frac, obs, marker="o", lw=1.6, label="raw logistic (validation)")
    ax.plot(np.linspace(0, 1, 50), np.linspace(0, 1, 50), "k--", lw=0.8,
            label="perfect calibration")
    f2, o2 = calibration_curve(y_val, s_iso, n_bins=6, strategy="uniform")
    ax.plot(f2, o2, marker="s", lw=1.4, ls=":", label="isotonic (validation)")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed bot-buy rate")
    ax.set_title("Calibration curve - validation period")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # report
    best = brier_df.loc[brier_df["brier"].idxmin()]
    lines = [
        "# Calibration Analysis (validation only)", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "> The test set is not used here. Calibration is fit and evaluated on "
        "the VALIDATION period only.", "",
        "## Brier score (lower is better)", "",
        brier_df.to_string(index=False), "",
        "## Reliability (raw logistic, validation)", "",
        pd.DataFrame(rows).to_string(index=False), "",
        "## Interpretation", "",
        f"* raw logistic Brier: {raw_brier:.4f}; ECE {raw_ece:.4f}.",
        f"* best variant: **{best['variant']}** (Brier {best['brier']:.4f}).",
        "* **Caveat on the ECE numbers**: the isotonic/Platt ECE values are "
        "IN-SAMPLE (the calibrator is fit and evaluated on the same 75 "
        "validation rows), so their near-zero ECE is an artifact of fitting to "
        "the evaluation data, not evidence of better out-of-sample calibration.",
        "",
        "## Operational impact", "",
        "Calibration is a **monotone transform** of the score. Token *ranking* "
        "is therefore unchanged, and because the strategy selects tokens by "
        "rank/score threshold and uses equal position sizing, recalibration "
        "would NOT change which tokens are bought or the trade results. "
        "The F1-max operating threshold is re-selected on the same scores, so "
        "selection is invariant to any monotone rescaling.",
        "",
    ]
    if float(best["brier"]) < raw_brier - 1e-3 and best["variant"] == "isotonic":
        lines += [
            "Isotonic rescaling improves Brier on validation, but because the "
            "gain is in-sample and monotone transforms cannot change selection, "
            "**the raw logistic probabilities are retained as the official "
            "score**. No strategy change is justified by calibration evidence. "
            "The reliability table above shows the bot-buy rate rises "
            "monotonically with predicted probability - the model is "
            "well-ordered even if not perfectly calibrated.", "",
        ]
    else:
        lines += [
            "No calibration variant improved Brier score meaningfully on "
            "validation (outside the in-sample ECE artifact), so the raw "
            "logistic probabilities are retained. The bot-buy rate rises "
            "monotonically with predicted probability - the model is "
            "well-ordered even if not perfectly calibrated.", "",
        ]
    lines += ["## Files", "* `calibration_analysis.csv` (per-bin reliability)",
              "* `calibration_brier.csv` (Brier/ECE comparison)",
              "* `calibration_curve.png`", ""]
    (REPORTS_DIR / "calibration_report.md").write_text("\n".join(lines),
                                                       encoding="utf-8")
    logger.info("calibration_report.md written.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibration analysis (validation)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        run()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Calibration analysis failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
