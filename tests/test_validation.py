"""Unit tests for generic validation helpers (no external data required)."""
import numpy as np
import pandas as pd
import pytest

from src.validation import (
    LeakageError,
    assert_all_before_or_at,
    check_monotonic,
    duplicate_count,
    filter_before_or_at,
    is_unique_key,
    missing_pct,
    verify_deployer_history_truncation,
)


def test_missing_pct():
    s = pd.Series([1.0, np.nan, 3.0, np.nan])
    assert missing_pct(s) == 50.0


def test_duplicate_count_default_and_subset():
    df = pd.DataFrame({"a": [1, 1, 2, 2, 2], "b": ["x", "x", "y", "y", "z"]})
    assert duplicate_count(df) == 2          # [1,x] and [2,y] each have 1 dup row
    assert duplicate_count(df, subset=["a"]) == 3  # a=1 twice, a=2 thrice


def test_is_unique_key():
    df = pd.DataFrame({"id": [1, 2, 3]})
    assert is_unique_key(df, "id")
    # Empty key means full-row uniqueness: all rows differ -> unique.
    assert is_unique_key(df, [])
    df2 = pd.DataFrame({"id": [1, 1]})
    assert not is_unique_key(df2, "id")
    dup_rows = pd.DataFrame({"id": [1, 1], "b": ["x", "x"]})
    assert not is_unique_key(dup_rows, [])  # full-row duplicate detected


def test_assert_all_before_or_at_clean():
    s = pd.Series([100, 200, 300])
    assert_all_before_or_at(s, 300, "slot")  # no raise


def test_assert_all_before_or_at_leaks():
    s = pd.Series([100, 400, 300])
    with pytest.raises(LeakageError):
        assert_all_before_or_at(s, 300, "slot")


def test_assert_all_before_or_at_datetime():
    ts = pd.to_datetime(["2025-01-01", "2025-01-02"])
    assert_all_before_or_at(ts, pd.Timestamp("2025-01-02"), "ts")
    with pytest.raises(LeakageError):
        assert_all_before_or_at(ts, pd.Timestamp("2025-01-01"), "ts")


def test_filter_before_or_at():
    df = pd.DataFrame({"slot": [10, 20, 30, 40], "v": [1, 2, 3, 4]})
    out = filter_before_or_at(df, "slot", 30)
    assert out["slot"].tolist() == [10, 20, 30]


def test_check_monotonic():
    assert check_monotonic(pd.Series([1, 2, 3]), "s")
    assert not check_monotonic(pd.Series([1, 3, 2]), "s")


def test_verify_deployer_history_truncation_detects_leak():
    history = pd.DataFrame({
        "deployer": ["A", "A", "B"],
        "ts": pd.to_datetime(["2025-01-05", "2025-01-08", "2025-02-01"]),
    })
    deployments = pd.DataFrame({
        "deployer": ["A", "B"],
        "deploy_time": pd.to_datetime(["2025-01-07", "2025-02-02"]),
    })
    offenders = verify_deployer_history_truncation(
        history, "deployer", "ts", deployments, "deploy_time")
    assert len(offenders) == 1
    assert offenders["deployer"].tolist() == ["A"]  # 2025-01-08 is after A's deploy


def test_verify_deployer_history_truncation_clean():
    history = pd.DataFrame({
        "deployer": ["A", "A"],
        "ts": pd.to_datetime(["2025-01-05", "2025-01-06"]),
    })
    deployments = pd.DataFrame({
        "deployer": ["A"],
        "deploy_time": pd.to_datetime(["2025-01-07"]),
    })
    offenders = verify_deployer_history_truncation(
        history, "deployer", "ts", deployments, "deploy_time")
    assert len(offenders) == 0
