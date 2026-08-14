"""Alias facade for the modeling package.

Re-exports the Phase-3 training/evaluation entry points under the name
``src.model`` so both spellings resolve to the same implementation.
"""
from src.modeling import (  # noqa: F401
    EXCLUDED_IDENTIFIERS,
    META_COLS,
    Phase3Runner,
    feature_columns,
    load_dataset,
    make_model,
    metrics_at,
    select_operating_threshold,
    threshold_sweep,
    train_best,
    verify_leakage_safety,
    verify_split,
)

__all__ = [
    "EXCLUDED_IDENTIFIERS",
    "META_COLS",
    "Phase3Runner",
    "feature_columns",
    "load_dataset",
    "make_model",
    "metrics_at",
    "select_operating_threshold",
    "threshold_sweep",
    "train_best",
    "verify_leakage_safety",
    "verify_split",
]
