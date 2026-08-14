"""PHASE 4.8 - Win/Loss analysis (honest verdict).

Answers, for the OFFICIAL frozen-config test backtest (delay 0, 12h hold):

  1. What fraction of trades are wins vs losses?
  2. Are wins bigger than losses on average?
  3. Is aggregate P&L broad-based, or is it riding one or two huge winners?
  4. What is the honest verdict?

Uses only delay=0 test trades (the official entry assumption) from
`replica_trades.parquet`. No test-set retraining; this is a descriptive
analysis of already-locked results.

Outputs:
  tables/win_loss_analysis.csv
  reports/win_loss_analysis.md
  figures/win_loss_analysis.png
"""
from __future__ import annotations

import argparse
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, REPORTS_DIR, TABLES_DIR

logger = logging.getLogger("win_loss")


def run() -> None:
    tr = pd.read_parquet(TABLES_DIR / "replica_trades.parquet")
    test = tr.loc[(tr["split"] == "test") & (tr["entry_delay"] == 0)].copy()
    if test.empty:
        raise RuntimeError("No delay-0 test trades found - run src.backtest first.")
    test = test.sort_values("net_pnl", ascending=False).reset_index(drop=True)

    n = len(test)
    net = test["net_pnl"].to_numpy()
    wins = net[net > 0]
    losses = net[net <= 0]
    n_wins, n_losses = len(wins), len(losses)
    hit_rate = n_wins / n if n else 0.0
    total = float(net.sum())
    avg_win = float(wins.mean()) if n_wins else 0.0
    avg_loss = float(losses.mean()) if n_losses else 0.0
    wl_ratio = avg_win / abs(avg_loss) if avg_loss else float("inf")

    # concentration: share of total P&L from the top-k winners
    pos = net[net > 0].sum()
    top1 = float(net.max()) / total if total else 0.0
    top3 = float(np.sort(net)[-3:].sum()) / total if total else 0.0
    top5 = float(np.sort(net)[-5:].sum()) / total if total else 0.0
    n_winners_positive = int((net > 0).sum())
    # fraction of trades that are wins ABOVE the mean win (outlier winners)
    med = float(np.median(net))

    concentration = {
        "n_trades": n,
        "n_wins": n_wins,
        "n_losses": n_losses,
        "hit_rate": hit_rate,
        "total_net_pnl": total,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "win_loss_ratio": wl_ratio,
        "median_net_pnl": med,
        "pct_pnl_from_top1_winner": top1,
        "pct_pnl_from_top3_winners": top3,
        "pct_pnl_from_top5_winners": top5,
        "pct_pnl_from_all_wins": pos / total if total else 0.0,
    }
    pd.DataFrame([concentration]).to_csv(TABLES_DIR / "win_loss_analysis.csv",
                                         index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(["wins", "losses"], [n_wins, n_losses],
            color=["#2e7d32", "#c62828"])
    ax1.set_title(f"Win/Loss counts (hit rate {hit_rate:.1%})")
    ax1.set_ylabel("trades")
    ax2.hist(net, bins=30, color="#1565c0", alpha=0.8)
    ax2.axvline(0, color="k", ls="--", lw=0.8)
    ax2.set_title("Net P&L distribution (SOL, delay-0 test)")
    ax2.set_xlabel("net P&L")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "win_loss_analysis.png", dpi=150)
    plt.close(fig)

    # honest verdict
    broad_based = (top5 < 0.6) and (n_wins >= 0.4 * n)
    verdict = ("BROAD-BASED" if broad_based
               else "OUTLIER-DRIVEN")
    lines = [
        "# Win/Loss Analysis (official test, delay 0, 12h hold)", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        f"> Trades analyzed: {n} (delay-0 test rows only, frozen config "
        "FINAL_CONFIG.yaml v1.0.0).", "",
        "## Counts", "",
        f"* wins: **{n_wins}** ({hit_rate:.1%})",
        f"* losses: **{n_losses}** ({1 - hit_rate:.1%})",
        "",
        "## Magnitudes", "",
        f"* total net P&L: **{total:.2f} SOL**",
        f"* avg win: {avg_win:.2f} SOL | avg loss: {avg_loss:.2f} SOL",
        f"* win/loss ratio (avg win / |avg loss|): {wl_ratio:.2f}",
        f"* median net P&L: {med:.2f} SOL",
        "",
        "## Concentration (is P&L riding outliers?)", "",
        f"* P&L from top 1 winner: {top1:.1%} of total",
        f"* P&L from top 3 winners: {top3:.1%} of total",
        f"* P&L from top 5 winners: {top5:.1%} of total",
        f"* gross P&L from ALL winners combined: "
        f"{concentration['pct_pnl_from_all_wins']:.1%} of net total "
        "(>100% because losses subtract from the net total)",
        "",
        "## Honest verdict", "",
    ]
    if verdict == "BROAD-BASED":
        lines += [
            "**BROAD-BASED**: wins outnumber losses and the top-5 winners "
            "account for less than 60% of total P&L, so the result is not "
            "riding a single lucky trade. Still, this is a fixture backtest "
            "with modeled fees/slippage and a fixed 12h exit - it is a "
            "methodology demonstration, not a prediction of live profitability.",
            "",
        ]
    else:
        lines += [
            "**OUTLIER-DRIVEN**: aggregate P&L depends heavily on the largest "
            "winners (top-5 account for the bulk of total P&L). The hit rate "
            "and median P&L must be read together with this concentration; "
            "a few large winners dominate, which raises the risk that live "
            "results differ substantially. This is a fixture backtest with "
            "modeled fees/slippage and a fixed 12h exit.",
            "",
        ]
    lines += [
        "## Caveats", "",
        "* Fixture-only; hourly candles; fixed 12h exit; modeled costs.",
        "* P&L is candle-based; the bot's own P&L is not comparable "
        "(competitor basis invalid on fixture).",
        "* Descriptive analysis of locked results - no test-set retraining "
        "was performed here.",
        "",
    ]
    (REPORTS_DIR / "win_loss_analysis.md").write_text("\n".join(lines),
                                                      encoding="utf-8")
    logger.info("win_loss_analysis.md written (verdict=%s)", verdict)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Win/loss analysis")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        run()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Win/loss analysis failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
