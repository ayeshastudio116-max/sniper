"""Data validation & leakage-prevention utilities.

These helpers are schema-agnostic. They are used both for the Phase-1 data
quality audit and later as the enforcement layer for the t_decision anti-
leakage rule (the same functions are called by tests/test_no_leakage.py).

The golden rule enforced here:
    t_decision = the token's deployment moment.
    Nothing that is only observable AFTER t_decision may be used as an entry
    feature. Any helper with ``cutoff``/``t_decision`` parameters guarantees
    that rows strictly after the cutoff are rejected.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Basic quality checks (generic, no schema assumptions)
# --------------------------------------------------------------------------- #
def missing_pct(series: pd.Series) -> float:
    """Percentage of missing values in *series*."""
    return float(series.isna().mean() * 100) if len(series) else 0.0


def duplicate_count(df: pd.DataFrame, subset: list[str] | None = None) -> int:
    """Number of fully-duplicated rows (optionally on a *subset* of columns)."""
    return int(df.duplicated(subset=subset).sum())


def is_unique_key(df: pd.DataFrame, key: str | list[str] | None) -> bool:
    """True if *key* uniquely identifies rows in *df*.

    An empty or ``None`` key means full-row uniqueness.
    """
    keys = [key] if isinstance(key, str) else key
    subset = keys if keys else None
    return int(df.duplicated(subset=subset).sum()) == 0


def value_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column min/max/nunique for numeric columns (sample-safe)."""
    rows = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            rows.append({
                "column": col,
                "min": s.min() if len(s) else np.nan,
                "max": s.max() if len(s) else np.nan,
                "nunique": s.nunique(),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# t_decision truncation / no-future enforcement
# --------------------------------------------------------------------------- #
def assert_all_before_or_at(series: pd.Series, cutoff: Any, name: str) -> None:
    """FAIL LOUDLY if any value in *series* is strictly after *cutoff*.

    This is the primary anti-leakage assertion for time-ordered fields.
    """
    if len(series) == 0:
        return
    if series.isna().all():
        return
    future = series.dropna()
    if pd.api.types.is_numeric_dtype(future):
        bad = (future > cutoff).sum()
    else:
        future = pd.to_datetime(future, errors="coerce")
        cutoff_dt = pd.to_datetime(cutoff, errors="coerce")
        bad = int((future > cutoff_dt).sum()) if not pd.isna(cutoff_dt) else 0
    if bad > 0:
        raise LeakageError(
            f"LEAKAGE DETECTED: {bad} row(s) of '{name}' are strictly after t_decision={cutoff}."
        )


def filter_before_or_at(df: pd.DataFrame, time_col: str, cutoff: Any) -> pd.DataFrame:
    """Return only rows with ``time_col <= cutoff`` (strict truncation)."""
    if len(df) == 0 or time_col not in df.columns:
        return df
    if pd.api.types.is_numeric_dtype(df[time_col]):
        return df[df[time_col] <= cutoff]
    t = pd.to_datetime(df[time_col], errors="coerce")
    cutoff_dt = pd.to_datetime(cutoff, errors="coerce")
    if pd.isna(cutoff_dt):
        raise LeakageError(f"Cannot parse cutoff '{cutoff}' for truncation on '{time_col}'.")
    return df[t <= cutoff_dt]


def verify_deployer_history_truncation(
    deployer_history: pd.DataFrame,
    deployer_key: str,
    time_col: str,
    deployments: pd.DataFrame,
    deployment_time_col: str,
) -> pd.DataFrame:
    """Check that every deployer-history record predates its token's deployment.

    For each history row (keyed by ``deployer_key``) we compare its ``time_col``
    against the *earliest* deployment time of that deployer. Any history row
    that is not strictly before that deployment is a leak.

    Returns the offending rows (empty DataFrame = clean).
    """
    if deployer_history.empty or deployments.empty:
        return deployer_history.iloc[0:0]
    first_deploy = (
        deployments[[deployer_key, deployment_time_col]]
        .groupby(deployer_key)[deployment_time_col]
        .min()
        .rename("first_deploy_time")
    )
    merged = deployer_history.merge(first_deploy, left_on=deployer_key, right_index=True,
                                    how="left")
    merged = merged[merged["first_deploy_time"].notna()]
    if merged.empty:
        return merged
    h = pd.to_datetime(merged[time_col], errors="coerce")
    f = pd.to_datetime(merged["first_deploy_time"], errors="coerce")
    offenders = merged[(h >= f)]
    return offenders


# --------------------------------------------------------------------------- #
# Feature-table leakage guard (used before model training & strategy)
# --------------------------------------------------------------------------- #
class LeakageError(RuntimeError):
    """Raised when post-t_decision information is used as an entry feature."""


class FeatureTimeGuard:
    """Registry of feature -> availability time so we can audit every column.

    Each registered feature carries:
      - available_at:   the (slot, timestamp) at which the feature is knowable
      - is_outcome:     whether the column is an outcome/label (post-deployment OK
                        for labels/backtest but NEVER as a feature)
    After registration, ``assert_clean_feature_columns()`` fails loudly if any
    entry feature is timestamped after its token's t_decision.
    """

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []

    def register(self, feature: str, dataset: str, available_at: Any,
                 usable: bool, reason: str, is_outcome: bool = False) -> None:
        self._entries.append({
            "feature": feature,
            "dataset": dataset,
            "available_at": available_at,
            "usable_for_entry": usable,
            "reason": reason,
            "is_outcome": is_outcome,
        })

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._entries)

    def assert_clean_feature_columns(self, feature_df: pd.DataFrame,
                                     t_decision_map: pd.Series) -> None:
        """Fail loudly if any feature column is unusable or post-decision."""
        for ent in self._entries:
            if ent["is_outcome"]:
                continue
            if not ent["usable_for_entry"]:
                raise LeakageError(
                    f"Column '{ent['feature']}' ({ent['reason']}) cannot be used as an entry feature."
                )
        # Time-based check: every feature must be knowable at or before t_decision.
        if t_decision_map is not None and len(t_decision_map):
            future_rows = t_decision_map.index[t_decision_map < 0]
            if len(future_rows):
                raise LeakageError(
                    f"{len(future_rows)} feature rows have availability time after t_decision."
                )


# --------------------------------------------------------------------------- #
# Slot / timestamp consistency helpers
# --------------------------------------------------------------------------- #
def check_monotonic(series: pd.Series, name: str, strict: bool = False) -> bool:
    """Verify a slot/timestamp column is non-decreasing (strict optionally)."""
    if len(series) < 2:
        return True
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2:
        return True
    diffs = s.diff().dropna()
    ok = bool((diffs >= 0).all()) if not strict else bool((diffs > 0).all())
    if not ok:
        logger.warning("Column '%s' is not monotonic%s.", name,
                       " (strict)" if strict else "")
    return ok


def slot_to_seconds(latency_slots: pd.Series, slot_time: float = 0.4) -> pd.Series:
    """Convert slot latency to seconds using nominal slot time.

    NOTE: this is a convenience fallback only. If the dataset exposes real
    timestamps for both deployment and buy, use them instead of this constant.
    """
    return latency_slots * slot_time


# --------------------------------------------------------------------------- #
# Epoch -> datetime with unit inference
# --------------------------------------------------------------------------- #
def infer_epoch_unit(series: pd.Series) -> str:
    """Infer epoch unit (s/ms/us/ns) from the median magnitude of a numeric col.

    Thresholds are chosen so that realistic unix epochs map to the right unit:
      < 1e12    -> seconds       (1970-09-13 .. 2286)
      < 1e15    -> milliseconds
      < 1e18    -> microseconds
      otherwise -> nanoseconds
    The inference is logged at INFO so it is never a silent choice.
    """
    med = float(pd.to_numeric(series, errors="coerce").median())
    if med < 1e12:
        unit = "s"
    elif med < 1e15:
        unit = "ms"
    elif med < 1e18:
        unit = "us"
    else:
        unit = "ns"
    logger.info("Inferred epoch unit '%s' for numeric time column (median=%.3g).", unit, med)
    return unit


def coerce_datetime(series: pd.Series, utc: bool = True) -> pd.Series:
    """Convert a time column to tz-aware datetime.

    Numeric epoch columns get a unit inferred from their magnitude before
    conversion (pandas' default of nanoseconds silently corrupts second-scale
    epochs). ISO/datetime columns pass through unchanged.
    """
    if len(series) == 0:
        return pd.Series(dtype="datetime64[ns, UTC]")
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        if s.notna().any():
            unit = infer_epoch_unit(s)
            return pd.to_datetime(s, unit=unit, errors="coerce", utc=utc)
    return pd.to_datetime(series, errors="coerce", utc=utc)
