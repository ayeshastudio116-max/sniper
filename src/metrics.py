"""PHASE 4 - Trading, risk and exit-analysis metrics for the replica backtest.

All functions are pure helpers; the strategy/backtest runners orchestrate them.
Metrics are computed on **realized** trades unless explicitly marked otherwise.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Trade / risk statistics
# --------------------------------------------------------------------------- #
def equity_path(exit_times: np.ndarray, net_pnl: np.ndarray,
                start_capital: float) -> tuple[np.ndarray, np.ndarray]:
    """Chronological equity path from a set of realized trades.

    The path starts at ``start_capital`` before the first exit and steps by the
    realized net P&L at each exit time (trades sorted by exit time, never by
    profitability). Returns ``(times, equity)`` sorted ascending.
    """
    if len(exit_times) == 0:
        return np.array([0.0]), np.array([start_capital])
    order = np.argsort(np.asarray(exit_times), kind="mergesort")
    t = np.asarray(exit_times, dtype=float)[order]
    pnl = np.asarray(net_pnl, dtype=float)[order]
    times = np.concatenate([[t[0] - 1.0], t])
    equity = np.concatenate([[start_capital], start_capital + np.cumsum(pnl)])
    return times, equity


def max_drawdown(equity: np.ndarray) -> dict[str, float]:
    """Maximum drawdown (absolute, pct of peak) and longest underwater run."""
    eq = np.asarray(equity, dtype=float)
    if len(eq) == 0:
        return {"max_drawdown": 0.0, "max_drawdown_pct": 0.0,
                "drawdown_duration": 0}
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    idx = int(np.argmin(dd))
    mdd = float(dd[idx])
    pct = float(mdd / peak[idx]) if peak[idx] > 0 else 0.0
    under = dd < -1e-12
    duration = 0
    cur = 0
    for flag in under:
        cur = cur + 1 if flag else 0
        duration = max(duration, cur)
    return {"max_drawdown": mdd, "max_drawdown_pct": pct,
            "drawdown_duration": int(duration)}


def trade_stats(net_pnl: np.ndarray, gross_pnl: np.ndarray,
                rois: np.ndarray, sizes: np.ndarray) -> dict[str, Any]:
    """Core trading metrics over a set of realized trades."""
    net = np.asarray(net_pnl, dtype=float)
    gross = np.asarray(gross_pnl, dtype=float)
    r = np.asarray(rois, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    n = len(net)
    if n == 0:
        return {k: 0.0 for k in (
            "n_trades", "capital_deployed", "avg_position_size", "avg_roi",
            "median_roi", "total_gross_pnl", "total_net_pnl", "avg_win",
            "avg_loss", "win_loss_ratio", "hit_rate", "volatility",
            "worst_trade", "best_trade")}
    wins = net[net > 0]
    losses = net[net < 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    wl_ratio = avg_win / abs(avg_loss) if avg_loss != 0.0 else (
        float("inf") if avg_win > 0 else 0.0)
    return {
        "n_trades": int(n),
        "capital_deployed": float(sizes.sum()),
        "avg_position_size": float(sizes.mean()),
        "avg_roi": float(r.mean()),
        "median_roi": float(np.median(r)),
        "total_gross_pnl": float(gross.sum()),
        "total_net_pnl": float(net.sum()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "win_loss_ratio": wl_ratio,
        "hit_rate": float((net > 0).mean()),
        "volatility": float(np.std(r, ddof=1)) if n > 1 else 0.0,
        "worst_trade": float(net.min()),
        "best_trade": float(net.max()),
    }


def full_stats(exit_times: np.ndarray, net_pnl: np.ndarray,
               gross_pnl: np.ndarray, rois: np.ndarray,
               sizes: np.ndarray, start_capital: float) -> dict[str, Any]:
    """Trade statistics plus drawdown over the chronological equity path."""
    stats = trade_stats(net_pnl, gross_pnl, rois, sizes)
    _t, eq = equity_path(exit_times, net_pnl, start_capital)
    stats.update(max_drawdown(eq))
    return stats


def drawdown_curve(equity: np.ndarray) -> np.ndarray:
    eq = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(eq)
    return eq - peak


# --------------------------------------------------------------------------- #
# Competitor exit analysis
# --------------------------------------------------------------------------- #
def competitor_exit_analysis(trades: pd.DataFrame,
                             slot_time: float = 0.4) -> dict[str, Any]:
    """Descriptive statistics over the competitor's buy->sell behavior.

    ``trades`` must be the target wallet's trade table with columns:
    mint, timestamp, slot, side, and optionally amount.
    This is descriptive only and never informs replica entries.
    """
    if trades.empty or "side" not in trades.columns:
        return {}
    buys = trades.loc[trades["side"] == "buy"].copy()
    sells = trades.loc[trades["side"] == "sell"].copy()
    n_buy_tokens = int(buys["mint"].nunique())
    n_sell_trades = int(len(sells))

    held: dict[str, dict] = {}
    for side, chunk in (("buy", buys), ("sell", sells)):
        for mint, g in chunk.groupby("mint"):
            d = held.setdefault(mint, {"buys": [], "sells": []})
            d[f"{side}s"].extend(g.sort_values("timestamp")[["timestamp", "slot"]]
                                 .values.tolist())

    first_sells, last_sells, holds_s, holds_slots = [], [], [], []
    sell_count_list, partial, burned = [], 0, 0
    never_sold = 0
    for mint, d in held.items():
        if not d["sells"]:
            never_sold += 1
            continue
        b = min(x[0] for x in d["buys"])
        bs = min(x[1] for x in d["buys"])
        sell_times = sorted(x[0] for x in d["sells"])
        sell_slots = sorted(x[1] for x in d["sells"])
        first_sells.append(sell_times[0] - b)
        last_sells.append(sell_times[-1] - b)
        holds_s.append(sell_times[-1] - b)
        holds_slots.append((sell_slots[-1] - bs) if bs is not None else None)
        sell_count_list.append(len(sell_times))
        if len(sell_times) > 1:
            partial += 1

    n_sold = len(holds_s)
    partial_freq = partial / n_sold if n_sold else 0.0
    return {
        "bought_tokens": n_buy_tokens,
        "sell_trades": n_sell_trades,
        "tokens_with_any_sell": n_sold,
        "tokens_never_sold": never_sold,
        "avg_hold_seconds": float(np.mean(holds_s)) if holds_s else 0.0,
        "median_hold_seconds": float(np.median(holds_s)) if holds_s else 0.0,
        "avg_hold_slots": float(np.mean([h for h in holds_slots
                                         if h is not None])) if holds_slots else 0.0,
        "avg_time_to_first_sell_s": float(np.mean(first_sells)) if first_sells else 0.0,
        "avg_time_to_final_sell_s": float(np.mean(last_sells)) if last_sells else 0.0,
        "avg_sells_per_token": float(np.mean(sell_count_list)) if sell_count_list else 0.0,
        "partial_exit_frequency": partial_freq,
        "burn_frequency": 0.0,
        "burn_note": "No burn transfers identifiable in provided data; reported as 0.",
    }


# --------------------------------------------------------------------------- #
# Token-selection overlap
# --------------------------------------------------------------------------- #
def selection_overlap(predicted: set, actual: set) -> dict[str, float]:
    """TP/FP/FN + precision/recall/F1 + Jaccard for two token-selection sets."""
    pred, act = set(predicted), set(actual)
    tp = float(len(pred & act))
    fp = float(len(pred - act))
    fn = float(len(act - pred))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    inter = len(pred & act)
    union = len(pred | act)
    jaccard = inter / union if union else 0.0
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "intersection_size": inter, "union_size": union,
        "overlap_pct": 100.0 * jaccard,
        "jaccard": jaccard,
        "precision": precision, "recall": recall, "f1": f1,
    }
