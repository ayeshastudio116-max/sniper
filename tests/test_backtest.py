"""Unit tests for Phase 4 (metrics, strategy, backtest helpers)."""
import numpy as np
import pandas as pd
import pytest

from src.metrics import (equity_path, full_stats, max_drawdown,
                         selection_overlap, trade_stats)
from src.strategy import position_sizes, strategy_thresholds


def test_trade_stats_basic():
    net = np.array([5.0, -3.0, 2.0])
    gross = np.array([5.2, -2.9, 2.1])
    rois = np.array([0.05, -0.03, 0.02])
    sizes = np.array([100.0, 100.0, 100.0])
    s = trade_stats(net, gross, rois, sizes)
    assert s["n_trades"] == 3
    assert np.isclose(s["total_net_pnl"], 4.0)
    assert np.isclose(s["hit_rate"], 2 / 3)
    assert np.isclose(s["avg_win"], 3.5)
    assert np.isclose(s["avg_loss"], -3.0)
    assert np.isclose(s["win_loss_ratio"], 3.5 / 3.0)
    assert np.isclose(s["worst_trade"], -3.0)
    assert np.isclose(s["best_trade"], 5.0)
    assert np.isclose(s["avg_position_size"], 100.0)


def test_max_drawdown_known_sequence():
    eq = np.array([100.0, 120.0, 90.0, 80.0, 130.0])
    dd = max_drawdown(eq)
    assert np.isclose(dd["max_drawdown"], -40.0)
    assert np.isclose(dd["max_drawdown_pct"], -40.0 / 120.0)
    assert dd["drawdown_duration"] == 2


def test_equity_path_chronological():
    t, eq = equity_path(np.array([10.0, 5.0, 7.0]),
                        np.array([1.0, -2.0, 3.0]), 100.0)
    # sorted by exit time: (5, -2), (7, 3), (10, 1)
    assert np.all(np.diff(t) > 0)
    assert np.isclose(eq[0], 100.0)
    np.testing.assert_allclose(eq, [100.0, 98.0, 101.0, 102.0])


def test_full_stats_includes_drawdown():
    t = np.array([1.0, 2.0, 3.0])
    net = np.array([10.0, -5.0, 3.0])
    s = full_stats(t, net, net, net / 100.0, np.full(3, 100.0), 1000.0)
    assert s["n_trades"] == 3
    assert "max_drawdown" in s
    assert "drawdown_duration" in s


def test_selection_overlap_counts():
    o = selection_overlap({"a", "b", "c"}, {"a", "d"})
    assert o["true_positives"] == 1.0
    assert o["false_positives"] == 2.0
    assert o["false_negatives"] == 1.0
    assert np.isclose(o["precision"], 1 / 3)
    assert np.isclose(o["recall"], 0.5)
    assert np.isclose(o["jaccard"], 0.25)
    assert np.isclose(o["overlap_pct"], 25.0)


def test_position_sizes_equal_weight():
    sizes = position_sizes(5, 1000.0)
    np.testing.assert_allclose(sizes, np.full(5, 200.0))


def test_position_sizes_fixed():
    sizes = position_sizes(7, 1000.0, fixed_size=10.0)
    np.testing.assert_allclose(sizes, np.full(7, 10.0))


def test_strategy_thresholds_validation_only():
    val = pd.DataFrame({"replica_probability":
                        np.linspace(0.05, 0.95, 10)})
    thr = strategy_thresholds(val, phase3_threshold=0.4275)
    assert thr["B_balanced"] == pytest.approx(0.4275)
    # high-precision threshold is a high score quantile; high-recall lower
    assert thr["A_high_precision"] >= 0.8
    assert thr["C_high_recall"] <= 0.6
