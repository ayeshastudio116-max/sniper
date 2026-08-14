"""Render the cover image for the submission (see outputs/reports/cover_design.md).

Produces a 1600x1000 px landscape PNG at outputs/figures/cover.png.

Design (from cover_design.md):
  1. dark navy-to-black vertical gradient (#0B1026 -> #000)
  2. a candlestick chart in teal/cyan (#00E5C7 up / #0072B2 down)
  3. a solid neon crosshair (#FF3B30) on the zero-block entry candle ('T+0')
  4. a dashed crosshair (#FFD60A) on a nearby candle ('replica')
  5. title block top-left (white bold sans)
  6. subtitle below the title (light gray)
  7. footer tag 'INTERPRETABLE ML + HONEST BACKTEST'

Honesty guardrail: no profit/win-rate claims on the image.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "cover.png"

W, H = 1600, 1000
NAVY = "#0B1026"
UP = "#00E5C7"
DOWN = "#0072B2"
CROSS = "#FF3B30"
REPLICA = "#FFD60A"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(NAVY)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # 1. vertical gradient background
    grad = np.linspace(1, 0, H).reshape(H, 1)
    base = np.array([0x0B / 255, 0x10 / 255, 0x26 / 255])
    top = np.array([0.0, 0.0, 0.0])
    bg = base[None, :] * grad + top[None, :] * (1 - grad)
    ax.imshow(np.tile(bg, (1, W, 1)), extent=[0, W, 0, H],
              aspect="auto", interpolation="nearest", zorder=0)

    # 2. candlestick chart (deterministic pseudo-random walk)
    rng = np.random.default_rng(7)
    n = 46
    x0, x1 = 560.0, 1260.0
    xs = np.linspace(x0, x1, n)
    bw = (x1 - x0) / n * 0.55
    close = 300 + np.cumsum(rng.normal(0, 14, n))
    close = np.clip(close, 120, 640)
    open_ = np.roll(close, 1)
    open_[0] = close[0] - 12
    hi = np.maximum(open_, close) + rng.uniform(4, 22, n)
    lo = np.minimum(open_, close) - rng.uniform(4, 22, n)
    for i in range(n):
        up = close[i] >= open_[i]
        c = UP if up else DOWN
        ax.plot([xs[i], xs[i]], [lo[i], hi[i]], color=c, lw=1.6,
                solid_capstyle="round", zorder=2)
        ax.add_patch(plt.Rectangle((xs[i] - bw / 2, min(open_[i], close[i])),
                                   bw, abs(close[i] - open_[i]) or 1,
                                   facecolor=c, edgecolor=c, zorder=2))

    # faint grid
    for y in np.linspace(150, 700, 6):
        ax.plot([x0 - 30, x1 + 30], [y, y], color="#1c2850", lw=0.8, zorder=1)

    # 3. solid crosshair on the zero-block entry candle (index 12), 'T+0'
    i0 = 12
    cx, cy = xs[i0], close[i0]
    ax.plot([cx, cx], [cy + 70, cy - 70], color=CROSS, lw=1.6, zorder=3)
    ax.plot([cx - 60, cx + 60], [cy, cy], color=CROSS, lw=1.6, zorder=3)
    ax.text(cx + 8, cy + 82, "T+0", color=CROSS, fontsize=13, fontweight="bold",
            zorder=4)

    # 4. dashed replica crosshair on a later candle (index 28)
    i1 = 28
    rx, ry = xs[i1], close[i1]
    ax.plot([rx, rx], [ry + 70, ry - 70], color=REPLICA, lw=1.6, ls="--", zorder=3)
    ax.plot([rx - 60, rx + 60], [ry, ry], color=REPLICA, lw=1.6, ls="--", zorder=3)
    ax.text(rx - 44, ry + 82, "replica", color=REPLICA, fontsize=13,
            fontweight="bold", zorder=4)

    # 5. title block (top-left)
    ax.text(80, H - 150, "SOLANA  |  SNIPER BOT  |  REVERSE ENGINEERING",
            color="white", fontsize=40, fontweight="bold", family="DejaVu Sans",
            zorder=5)
    # 6. subtitle
    ax.text(80, H - 205,
            "Reverse-engineered selection rules + an independent replica "
            "strategy, validated with a\nleakage-safe chronological backtest.",
            color="#B8C0D8", fontsize=19, family="DejaVu Sans", zorder=5,
            linespacing=1.4)

    # 7. footer
    ax.text(W / 2, 46, "INTERPRETABLE ML + HONEST BACKTEST", color="#6E7A9E",
            fontsize=15, ha="center", family="DejaVu Sans", zorder=5)

    fig.savefig(OUT, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"cover written: {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
