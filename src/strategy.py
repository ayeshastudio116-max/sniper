"""PHASE 4 - Replica scoring, strategy definitions and position sizing.

The replica score is the final Phase-3 pipeline's predicted probability of the
target bot buying the token, computed only from features available at
``t_decision``. Thresholds are derived from the VALIDATION period only.
"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.modeling import META_COLS, load_dataset

PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"

# Strategy definitions. Thresholds are placeholder values; the runner fills
# quantile / F1-max thresholds from validation scores before use.
STRATEGY_PRESETS = {
    "A_high_precision": {"style": "quantile", "q": 0.90,
                         "description": "very selective - only high-confidence tokens"},
    "B_balanced": {"style": "phase3_f1max",
                   "description": "Phase-3 F1-max operating threshold (validation)"},
    "C_high_recall": {"style": "quantile", "q": 0.50,
                      "description": "lower threshold - capture more competitor buys"},
}


def load_final_pipeline():
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"{PIPELINE_PATH} not found. Run Phase 3 (python -m src.modeling) first.")
    return joblib.load(PIPELINE_PATH)


def verify_feature_match(pipeline, feats: list[str]) -> None:
    """Assert the pipeline's expected inputs match the Phase-3 feature set."""
    prep = pipeline.named_steps["prep"]
    expected = [c for c in prep.feature_names_ if not c.endswith("_is_missing")]
    if set(expected) != set(feats):
        raise RuntimeError(
            "FEATURE MISMATCH: pipeline expects a different feature set than "
            "model_dataset.parquet.\n"
            f"expected: {expected}\nfound:    {list(feats)}")
    if sorted(expected) != sorted(feats):
        raise RuntimeError("FEATURE ORDER MISMATCH: pipeline feature order differs "
                           "from dataset.")


def replica_scores(ds: pd.DataFrame, pipeline, feats: list[str]) -> pd.DataFrame:
    """Predicted probability + normalized 0-100 score for every deployment.

    ``replica_score_0_100`` is a purely monotone rescaling of the probability
    (probability * 100), so it uses no future information beyond the model's
    own features at ``t_decision``.
    """
    prob = pipeline.predict_proba(ds[feats])[:, 1]
    return pd.DataFrame({
        "token_id": ds["token_id"].to_numpy(),
        "deploy_time": ds["deploy_time"].to_numpy(),
        "deploy_slot": ds["deploy_slot"].to_numpy(),
        "bot_bought": ds["bot_bought"].to_numpy(),
        "replica_probability": prob,
        "replica_score_0_100": prob * 100.0,
    })


def strategy_thresholds(val_scores: pd.DataFrame,
                        phase3_threshold: float) -> dict[str, float]:
    """Validation-derived threshold for each strategy preset.

    Quantile strategies use the empirical quantile of VALIDATION scores.
    The balanced strategy reuses the Phase-3 locked operating threshold
    (itself F1-max on validation only).
    """
    q = val_scores["replica_probability"]
    out = {
        "A_high_precision": float(q.quantile(STRATEGY_PRESETS["A_high_precision"]["q"])),
        "B_balanced": float(phase3_threshold),
        "C_high_recall": float(q.quantile(STRATEGY_PRESETS["C_high_recall"]["q"])),
    }
    for name, t in out.items():
        t = float(t)
        t = min(max(t, 0.0), 1.0)
        out[name] = t
    return out


def evaluate_strategy(scores: pd.DataFrame, threshold: float,
                      description: str) -> dict[str, Any]:
    """Selection-quality metrics for one strategy on one period."""
    pred = scores["replica_probability"] >= threshold
    actual = scores["bot_bought"] == 1
    tp = int((pred & actual).sum())
    fp = int((pred & ~actual).sum())
    fn = int((~pred & actual).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "strategy": description,
        "threshold": float(threshold),
        "n_selected": int(pred.sum()),
        "predicted_selection_rate": float(pred.mean()),
        "competitor_overlap": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def select_final_strategy(eval_rows: list[dict],
                          prefer: str = "B_balanced") -> str:
    """Choose the final strategy on validation quality only.

    Selection rule: best validation F1 among strategies with at least 5
    selected tokens; the balanced strategy wins ties / near-ties (within 0.01
    F1) to stay consistent with the Phase-3 locked operating point.
    """
    eligible = [r for r in eval_rows if r["n_selected"] >= 5]
    if not eligible:
        return prefer
    eligible = sorted(eligible, key=lambda r: (-r["f1"], -r["precision"]))
    best = eligible[0]
    balanced = next((r for r in eligible if r["strategy"] == prefer), None)
    if balanced is not None and best["f1"] - balanced["f1"] <= 0.01:
        return prefer
    return best["strategy"]


def position_sizes(n_trades: int, total_capital: float,
                   fixed_size: float | None = None) -> np.ndarray:
    """Equal capital allocation per selected token (no leverage).

    If ``fixed_size`` is given, every trade uses that size instead (assumes the
    account can fund all concurrent positions). Otherwise each trade is
    ``total_capital / n_trades``.
    """
    if n_trades <= 0:
        return np.array([])
    if fixed_size is not None:
        return np.full(n_trades, float(fixed_size))
    return np.full(n_trades, total_capital / n_trades)


def phase3_operating_threshold() -> float:
    """Read the locked Phase-3 operating threshold (validation-derived)."""
    import pandas as pd
    from src.config import TABLES_DIR
    path = TABLES_DIR / "model_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run Phase 3 (python -m src.modeling) first.")
    comp = pd.read_csv(path)
    row = comp.iloc[0]
    return float(row["threshold"])


def load_split() -> dict[str, pd.DataFrame]:
    from src.modeling import verify_split
    return verify_split(load_dataset())


def to_epoch_seconds(ts) -> float:
    return float(pd.Timestamp(ts).timestamp())
