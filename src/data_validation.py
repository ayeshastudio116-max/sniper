"""Alias facade for data validation.

Re-exports every public helper from ``src.validation`` under a stable, discoverable
name (``src.data_validation``) so imports never have to change between phases.
"""
from src.validation import (  # noqa: F401
    FeatureTimeGuard,
    LeakageError,
    assert_all_before_or_at,
    check_monotonic,
    coerce_datetime,
    duplicate_count,
    filter_before_or_at,
    infer_epoch_unit,
    is_unique_key,
    missing_pct,
    slot_to_seconds,
    value_ranges,
    verify_deployer_history_truncation,
)

__all__ = [
    "FeatureTimeGuard",
    "LeakageError",
    "assert_all_before_or_at",
    "check_monotonic",
    "coerce_datetime",
    "duplicate_count",
    "filter_before_or_at",
    "infer_epoch_unit",
    "is_unique_key",
    "missing_pct",
    "slot_to_seconds",
    "value_ranges",
    "verify_deployer_history_truncation",
]
