"""Unit tests for FINAL OPTIMIZATION phase modules.

Tests pure functions from src/calibration and src/strategy_optimization so the
optimization discipline itself is covered by the suite without requiring the
full pipeline to re-run.
"""
import numpy as np
import pytest

from src.calibration import brier_score, expected_calibration_error, reliability_rows
from src.strategy_optimization import _backtest_args, _sel_metrics


def test_brier_score_perfect():
    y = np.array([0, 1, 1, 0])
    assert brier_score(y, y) == pytest.approx(0.0)


def test_brier_score_known():
    y = np.array([1, 0])
    s = np.array([1.0, 0.0])
    assert brier_score(y, s) == pytest.approx(0.0)
    s2 = np.array([0.0, 1.0])
    assert brier_score(y, s2) == pytest.approx(1.0)


def test_ece_perfect_calibration_zero():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, s, n_bins=4) == pytest.approx(0.0)


def test_reliability_rows_counts_and_ordering():
    y = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0])
    s = np.linspace(0.05, 0.95, len(y))
    rows = reliability_rows(y, s, n_bins=4)
    # bins are disjoint and cover all samples
    total_n = sum(r["n"] for r in rows)
    assert total_n == len(y)
    assert all(r["bin_low"] < r["bin_high"] for r in rows)
    # mean_predicted sits within its own bin
    for r in rows:
        assert r["bin_low"] <= r["mean_predicted"] < r["bin_high"]


def test_sel_metrics_perfect():
    pred = {"a", "b", "c"}
    actual = {"a", "b", "c"}
    m = _sel_metrics(pred, actual)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["n_selected"] == 3


def test_sel_metrics_partial():
    pred = {"a", "b", "x"}
    actual = {"a", "c"}
    m = _sel_metrics(pred, actual)
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(0.5)
    assert m["n_selected"] == 3


def test_sel_metrics_empty_pred():
    m = _sel_metrics(set(), {"a"})
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0


def test_backtest_args_matches_runner_shape():
    ns = _backtest_args("data", 12.0)
    assert ns.capital == 1000.0
    assert ns.fee_per_trade == 0.0001
    assert ns.priority_fee == 0.0005
    assert ns.slippage == 0.005
    assert ns.fixed_size is None
    assert ns.take_profit is None
    assert ns.stop_loss is None
    assert ns.hold_hours == 12.0
