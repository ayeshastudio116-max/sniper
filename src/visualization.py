"""Shared publication-quality plotting helpers.

All competition figures are produced through this module so the style is
consistent: a single colorblind-friendly palette, grids, axis labels and
``dpi=150`` PNG output. Functions are thin wrappers - no analysis logic lives
here, so figure generation can never alter results.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-aware qualitative palette (Okabe-Ito).
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
           "#56B4E9", "#F0E442", "#000000"]

GRID_ALPHA = 0.3


def set_style() -> None:
    """Apply the project-wide matplotlib style (safe to call repeatedly)."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:  # noqa: BLE001  (older matplotlib has no seaborn styles)
        plt.style.use("default")
    plt.rcParams.update({
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def save_figure(fig, out_dir: Path, name: str, close: bool = True) -> Path:
    """Save *fig* to ``out_dir/name.png`` (dpi 150) and return the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if close:
        plt.close(fig)
    return path


def bar_chart(labels: list[str], values, out_dir: Path, name: str,
              title: str, xlabel: str = "", ylabel: str = "",
              values_text: bool = True) -> Path:
    """Vertical bar chart with optional value labels."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, values, color=color(0))
    if values_text:
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:,.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=GRID_ALPHA)
    return save_figure(fig, out_dir, name)


def hist_chart(series: pd.Series, out_dir: Path, name: str, title: str,
               xlabel: str, bins: int = 40, color: str | None = None) -> Path:
    """Histogram with a median marker (numeric series only)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return out_dir / f"{name}.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(s, bins=bins, color=color or color(0), edgecolor="white")
    med = float(s.median())
    ax.axvline(med, color="k", ls="--", lw=1.2, label=f"median {med:,.2f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.legend()
    ax.grid(alpha=GRID_ALPHA)
    return save_figure(fig, out_dir, name)


def line_chart(x, y, out_dir: Path, name: str, title: str, xlabel: str,
               ylabel: str, color: str | None = None, fill_below: bool = False) -> Path:
    """Line chart; optionally shades the area below the line."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, lw=1.6, color=color or color(0))
    if fill_below:
        ax.fill_between(x, y, alpha=0.15, color=color or color(0))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=GRID_ALPHA)
    return save_figure(fig, out_dir, name)


def dual_line(x, y1, y2, out_dir: Path, name: str, title: str, xlabel: str,
              ylabel: str, label1: str, label2: str,
              c1: str | None = None, c2: str | None = None) -> Path:
    """Two-overlay line chart for competitor-vs-replica comparisons."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y1, lw=1.6, color=c1 or color(0), label=label1)
    ax.plot(x, y2, lw=1.6, color=c2 or color(1), label=label2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=GRID_ALPHA)
    return save_figure(fig, out_dir, name)


def barh_importance(rows: pd.DataFrame, out_dir: Path, name: str,
                    title: str, xlabel: str) -> Path:
    """Horizontal bar chart ordered by a numeric 'importance' column."""
    df = rows.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.35 * len(df))))
    ax.barh(df["feature"], df["importance"], color=color(0))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=GRID_ALPHA)
    return save_figure(fig, out_dir, name)
