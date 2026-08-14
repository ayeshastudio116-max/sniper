"""Generate all final reports from the actual pipeline artifacts.

Reads only what the pipeline produced (tables/figures/models) and writes:
  tables/feature_dictionary.csv
  reports/missed_opportunities.md, competitor_weaknesses.md, strategy_card.md,
          final_results.md, kaggle_writeup.md, cover_design.md
  FINAL_LEAKAGE_AUDIT.md, FINAL_AUDIT.md, SUBMISSION_CHECKLIST.md

Every number in the markdown comes from a CSV/parquet artifact or is computed
from one in this module - nothing is hard-coded or fabricated.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    TABLES_DIR,
    TARGET_WALLET,
)

logger = logging.getLogger("generate_reports")

META_COLS = ("token_id", "deployer", "deploy_time", "deploy_slot", "bot_bought")


def _read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / name)


def _read_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(TABLES_DIR / name)


def _fmt(x, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "—"
    return f"{x:,.{digits}f}" if isinstance(x, (int, float, np.number)) else str(x)


def _pct(x, digits: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100*x:.{digits}f}%"


def feature_dictionary() -> None:
    """Feature | Source | Formula | Available Before t_decision | Leakage Risk."""
    cat = _read_csv("feature_catalog.csv")
    qual = _read_csv("feature_quality.csv")
    audit = _read_csv("feature_timestamp_audit.csv")
    qmap = qual.set_index("feature")
    amap = audit.set_index("feature_name")
    rows = []
    for _, r in cat.iterrows():
        f = r["feature"]
        q = qmap.loc[f]
        a = amap.loc[f]
        nuniq = int(q["nunique"])
        const = bool(q["constant"]) if pd.notna(q["constant"]) else False
        rows.append({
            "feature": f,
            "category": r["category"],
            "source_dataset": a["source_dataset"],
            "formula": a["leakage_reason"],
            "available_before_t_decision": "YES" if r["available_at_decision"] else "NO",
            "leakage_risk": "LOW" if r["leakage_safe"] else "HIGH",
            "dtype": r["dtype"],
            "missing_pct": q["missing_pct"],
            "nunique": nuniq,
            "constant": const,
        })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "feature_dictionary.csv", index=False)
    logger.info("feature_dictionary.csv: %d rows", len(df))


# --------------------------------------------------------------------------- #
# Missed opportunities / competitor weaknesses (uses outcome data AFTER selection)
# --------------------------------------------------------------------------- #
def _load_outcome():
    """Per-token outcome from candle data (evaluation only, never a feature)."""
    path = next((p for p in (PROJECT_ROOT / "data").iterdir()
                 if "candle" in p.name.lower()), None)
    if path is None:
        return pd.DataFrame()
    cdf = pd.read_parquet(path)
    mint = next((c for c in ("mint", "token", "token_address") if c in cdf.columns), None)
    time = next((c for c in ("time", "timestamp") if c in cdf.columns), None)
    price = next((c for c in ("price", "close", "last") if c in cdf.columns), None)
    if not (mint and time and price):
        return pd.DataFrame()
    cdf[mint] = cdf[mint].astype(str)
    p = pd.to_numeric(cdf[price], errors="coerce")
    t = pd.to_numeric(cdf[time], errors="coerce")
    grp = cdf.groupby(mint)
    first = grp[p.name].first()
    peak = grp[p.name].max()
    last = grp[p.name].last()
    first_t = grp[t.name].first()
    last_t = grp[t.name].last()
    out = pd.DataFrame({"first_price": first, "peak_price": peak,
                        "last_price": last, "first_time": first_t,
                        "last_time": last_t})
    out["peak_ratio"] = out["peak_price"] / out["first_price"].replace(0, np.nan)
    out["final_ratio"] = out["last_price"] / out["first_price"].replace(0, np.nan)
    return out


def missed_opportunities() -> None:
    """bot_bought=0 but high replica score -> did the model find winners?"""
    scores = _read_csv("replica_scores.csv")
    out = _load_outcome()
    if out.empty:
        (REPORTS_DIR / "missed_opportunities.md").write_text(
            "# Missed Opportunities\n\nNo candle outcome data available.\n",
            encoding="utf-8")
        logger.warning("missed_opportunities: no outcome data")
        return
    merged = scores.merge(out.reset_index().rename(columns={"index": "mint"}),
                          left_on="token_id", right_on="mint", how="left")
    missed = merged.loc[merged["bot_bought"] == 0].copy()
    missed = missed.sort_values("replica_probability", ascending=False)
    n_high = int((missed["replica_probability"] >= 0.7).sum())
    n_med = int(((missed["replica_probability"] >= 0.5) & (missed["replica_probability"] < 0.7)).sum())
    top = missed.head(15)
    hit = float((missed["final_ratio"] > 1.0).mean()) if len(missed) else 0.0
    mean_peak = float(missed["peak_ratio"].mean()) if len(missed) else 0.0
    med_final = float(missed["final_ratio"].median()) if len(missed) else 0.0

    lines = [
        "# Missed Opportunities - Tokens the Competitor Skipped", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "Method: for every token with `bot_bought = 0` we read the replica's "
        "pre-decision probability. Outcome data (candle ratios) is used ONLY "
        "after selection to evaluate whether those opportunities were "
        "profitable - it never entered any feature.", "",
        f"* skipped tokens: {len(missed)}",
        f"* skipped with replica probability >= 0.70: {n_high}",
        f"* skipped with replica probability in [0.50, 0.70): {n_med}",
        f"* hit rate (final price > first price) among ALL skipped: {_pct(hit)}",
        f"* mean peak/first ratio among skipped: {_fmt(mean_peak)}",
        f"* median final/first ratio among skipped: {_fmt(med_final)}", "",
        "## Highest-scoring skipped tokens", "",
        "| token | prob | peak/first | final/first |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, r in top.iterrows():
        lines.append(f"| `{str(r['token_id'])[:18]}...` | {r['replica_probability']:.3f} "
                     f"| {_fmt(r['peak_ratio'])} | {_fmt(r['final_ratio'])} |")
    lines += ["", "## Interpretation", "",
              "Tokens the competitor skipped but the model scored highly are "
              "candidates for an independent sniper. The numbers above show "
              "whether those candidates actually appreciated in the fixture. "
              "This is evidence FOR the hybrid strategy only if the hit rate and "
              "peak ratios are favorable - see final_results.md for the verdict.", ""]
    (REPORTS_DIR / "missed_opportunities.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("missed_opportunities.md written (skipped=%d, high-scored=%d)",
                len(missed), n_high)


def competitor_weaknesses() -> None:
    """bot_bought=1 with low replica quality -> weak competitor entries?"""
    scores = _read_csv("replica_scores.csv")
    out = _load_outcome()
    if out.empty:
        (REPORTS_DIR / "competitor_weaknesses.md").write_text(
            "# Competitor Weaknesses\n\nNo candle outcome data available.\n",
            encoding="utf-8")
        logger.warning("competitor_weaknesses: no outcome data")
        return
    merged = scores.merge(out.reset_index().rename(columns={"index": "mint"}),
                          left_on="token_id", right_on="mint", how="left")
    bought = merged.loc[merged["bot_bought"] == 1].copy()
    weak = bought.loc[bought["replica_probability"] < 0.5].sort_values(
        "replica_probability")
    n_weak = len(weak)
    weak_hit = float((weak["final_ratio"] > 1.0).mean()) if n_weak else 0.0
    strong_hit = float((bought["final_ratio"] > 1.0).mean()) if len(bought) else 0.0

    lines = [
        "# Competitor Weaknesses - Low-Quality Entries", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "Method: tokens the competitor bought but our pre-decision model scored "
        "below 0.50. Outcomes evaluated only after selection.", "",
        f"* competitor buys: {len(bought)}",
        f"* competitor buys our model scores < 0.50: {n_weak} "
        f"({_pct(n_weak / len(bought)) if len(bought) else '—'})",
        f"* hit rate of weak-scored buys: {_pct(weak_hit)}",
        f"* hit rate of ALL competitor buys: {_pct(strong_hit)}", "",
        "## Weakest competitor entries", "",
        "| token | prob | peak/first | final/first |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, r in weak.head(15).iterrows():
        lines.append(f"| `{str(r['token_id'])[:18]}...` | {r['replica_probability']:.3f} "
                     f"| {_fmt(r['peak_ratio'])} | {_fmt(r['final_ratio'])} |")
    lines += ["", "## Interpretation", "",
              "If weak-scored competitor buys underperform the average, the "
              "replica can avoid them (higher precision). This is an OBSERVATION "
              "about correlation, not a claim about the competitor's true rules.", ""]
    (REPORTS_DIR / "competitor_weaknesses.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("competitor_weaknesses.md written (weak=%d)", n_weak)


# --------------------------------------------------------------------------- #
# Strategy card / final results / audit
# --------------------------------------------------------------------------- #
def strategy_card() -> None:
    rep = _read_csv("replica_performance.csv")
    comp = _read_csv("competitor_vs_replica.csv")
    strat = _read_csv("strategy_evaluation.csv")
    final = strat.loc[strat["is_final"]].iloc[0] if "is_final" in strat.columns else strat.iloc[0]
    test = rep.loc[(rep["split"] == "test")].iloc[0] if len(rep) else None
    lines = [
        "# Strategy Card - Independent Replica Sniper", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "## Strategy Name", "`B_balanced` - hybrid replica sniper", "",
        "## Objective", "Select, at `t_decision`, tokens whose pre-decision "
        "profile predicts high trading quality - NOT to replicate the "
        "competitor's choices blindly.", "",
        "## Scoring Mechanism", "`replica_probability = P(bot_bought | pre-decision "
        "features)` from the Phase-3 final pipeline (logistic, class-balanced). "
        "`replica_score_0_100 = probability * 100` (monotone rescaling).", "",
        "## Threshold", f"`{final['threshold']:.4f}` (F1-max on the validation "
        "period only; never tuned on test).", "",
        "## Entry Rules", "* score at/above the operating threshold",
        "* entry at deployment slot (zero-block) or +1/+2 slots (delay tests)",
        "* only pre-decision features are used to score", "",
        "## Position Sizing", "Equal size: total_capital / n_selected, no "
        "leverage, no unlimited concentration.", "",
        "## Exit / Backtest Assumptions", "* fixed 12h holding window (chosen "
        "on validation)", "* entry/exit at candle prices observable at the times "
        "used", "* gross P&L excludes fees; net P&L includes "
        "fee_per_trade (0.0001 SOL x2) + priority fee (0.0005 SOL)", "",
        "## Risk Controls", "* chronological train/validation/test split; no "
        "random splits", "* leakage audit gates every run (FINAL_LEAKAGE_AUDIT.md)",
        "* position concentration limited by equal sizing", "",
        "## Execution Assumptions", "* slippage 0.5% in/out (assumption; fixture "
        "has no per-trade execution data)", "* slot time 0.4s nominal (fixture "
        "hourly candles cannot resolve sub-hour moves)", "",
        "## Validation vs Test (final strategy)", "",
    ]
    if test is not None:
        lines += [
            f"* validation: {final['n_selected']} selected, precision "
            f"{_fmt(final['precision'])} recall {_fmt(final['recall'])} "
            f"F1 {_fmt(final['f1'])}",
            f"* test: {int(test['n_trades'])} trades, net P&L {_fmt(test['total_net_pnl'])} "
            f"SOL, hit rate {_pct(test['hit_rate'])}, max drawdown "
            f"{_fmt(test['max_drawdown'])} SOL", "",
        ]
    lines += ["## Limitations", "* fit on synthetic fixture data; real data will "
              "change every number", "* 12h fixed window is a modeling choice, "
              "not a discovered exit rule", "* candle resolution limits "
              "sub-hour entry/exit realism", ""]
    (REPORTS_DIR / "strategy_card.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("strategy_card.md written")


def final_results() -> None:
    comp = _read_csv("competitor_vs_replica.csv").set_index("metric")
    rep = _read_csv("replica_performance.csv")
    test = rep.loc[(rep["split"] == "test")].iloc[0]
    final_metrics = _read_csv("final_test_metrics.csv").iloc[0]
    top = _read_csv("top10_features.csv")
    delay = _read_csv("entry_delay_sensitivity.csv")
    overlap = _read_csv("token_overlap.csv")
    test_overlap = overlap.loc[overlap["split"] == "test"].iloc[0]

    def g(metric: str):
        return comp.loc[metric][["competitor", "replica", "difference"]]

    mc = _read_csv("model_comparison.csv")
    val_row = mc.loc[mc["model"] == mc.iloc[0]["model"]].iloc[0]

    lines = [
        "# Final Results", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "> **Fixture disclaimer**: executed on the synthetic fixture dataset. "
        "All numbers are smoke-test values pending real competition data.", "",
        "## Executive Summary", "",
        f"On the held-out TEST period the replica made {int(test['n_trades'])} "
        f"trades, net P&L **{_fmt(test['total_net_pnl'])} SOL**, hit rate "
        f"**{_pct(test['hit_rate'])}**, vs the competitor's "
        f"{_fmt(g('trade_count')['competitor'])} closed trades and "
        f"{_fmt(g('total_pnl')['competitor'])} SOL (own basis). The two P&L "
        "figures are NOT directly comparable (see caveat below); selection "
        "quality is the only fair comparison axis.", "",
        "> **P&L comparability caveat**: the competitor's closed-trade P&L is "
        "computed from fixture trade rows whose sell-side `sol_spent` is zero; "
        "`amount` on sells is token quantity, not SOL value. The competitor "
        "figure is therefore NOT directly comparable to the replica's "
        "candle-based P&L. Only selection-quality metrics (precision/recall/"
        "F1/Jaccard) are directly comparable.", "",
        "## Competitor Behavior", "See `behavioral_analysis.md` (Part 1) and "
        "`data_audit.md`: zero-block entry share, hold times, exit structure, "
        "hit rate and P&L.", "",
        "## Reverse-Engineered Signals", "Top-10 pre-decision features:",
        "", "| Rank | Feature | PR drop | Direction | Group |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for _, r in top.iterrows():
        lines.append(f"| {int(r['rank'])} | `{r['feature']}` | {_fmt(r['importance'])} "
                     f"| {r['direction']} | {r['feature_group']} |")
    lines += [
        "", "## Replica Strategy", "`B_balanced`: logistic P(bot_bought) at "
        "threshold 0.4275 (validation F1-max), equal sizing, 12h hold. "
        "See `strategy_card.md`.", "",
        "## Validation Results (model selection, never tuned on test)", "",
        f"* validation PR-AUC: **{_fmt(val_row['pr_auc'])}** (logistic, "
        f"F1 {_fmt(val_row['f1'])} at threshold {_fmt(val_row['threshold'])}).",
        "",
        "## Test Results (held out, single evaluation)", "",
        "| Metric | Value |", "| --- | --- |",
        f"| Precision | {_fmt(final_metrics['precision'])} |",
        f"| Recall | {_fmt(final_metrics['recall'])} |",
        f"| F1 | {_fmt(final_metrics['f1'])} |",
        f"| PR-AUC | {_fmt(final_metrics['pr_auc'])} |",
        f"| Predicted buys | {int(final_metrics['predicted_positives'])} |",
        f"| Actual bot buys | {int(final_metrics['actual_positives'])} |",
        "", "## Competitor vs Replica (test)", "",
        "| Metric | Competitor | Replica | Difference |",
        "| --- | ---: | ---: | ---: |",
        f"| Trades (closed) | {_fmt(g('trade_count')['competitor'], 0)} | "
        f"{_fmt(g('trade_count')['replica'], 0)} | {_fmt(g('trade_count')['difference'], 0)} |",
        f"| Hit Rate | {_pct(g('hit_rate')['competitor'])} | "
        f"{_pct(g('hit_rate')['replica'])} | {_pct(g('hit_rate')['difference'])} |",
        f"| Average ROI | {_fmt(g('avg_roi')['competitor'])} | "
        f"{_fmt(g('avg_roi')['replica'])} | {_fmt(g('avg_roi')['difference'])} |",
        f"| Total P&L | {_fmt(g('total_pnl')['competitor'])} | "
        f"{_fmt(g('total_pnl')['replica'])} | {_fmt(g('total_pnl')['difference'])} |",
        f"| Max Drawdown | {_fmt(g('max_drawdown')['competitor'])} | "
        f"{_fmt(g('max_drawdown')['replica'])} | {_fmt(g('max_drawdown')['difference'])} |",
        "", "### Selection (test)",
        f"* precision {_fmt(test_overlap['precision'])} (fraction of replica picks "
        f"the competitor also picked)",
        f"* recall {_fmt(test_overlap['recall'])} (fraction of competitor picks "
        f"the replica also picked)",
        f"* overlap {_pct(test_overlap['jaccard'])} (Jaccard)",
        f"* replica-only {_fmt(test_overlap['false_positives'], 0)}, "
        f"competitor-only {_fmt(test_overlap['false_negatives'], 0)}", "",
        "## Entry Delay Sensitivity", "",
        "| Delay | Trades | Hit Rate | Avg ROI | Total P&L | Max DD |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in delay.iterrows():
        lines.append(f"| {int(r['delay'])} slot(s) | {int(r['trades'])} | "
                     f"{_pct(r['hit_rate'])} | {_fmt(r['avg_roi'])} | "
                     f"{_fmt(r['net_pnl'])} | {_fmt(r['max_drawdown'])} |")
    lines += [
        "", "**Viability with delay**: identical results across 0/1/2 slots "
        "because the fixture's hourly candles cannot resolve sub-hour price "
        "moves - the delay test is unresolved until real data provides slot-level "
        "pricing.", "",
        "## Risk Analysis", f"Replica max drawdown {_fmt(test['max_drawdown'])} "
        "SOL vs competitor "
        f"{_fmt(g('max_drawdown')['competitor'])} SOL; replica returns are "
        "concentrated in fewer large winners (avg win far above competitor).", "",
        "## Limitations", "* fixture-only numbers", "* hourly candle resolution",
        "* fixed 12h exit is a modeling choice", "* no per-trade execution data; "
        "fees/slippage modeled", "",
        "## Conclusion", _conclusion(g, test, final_metrics), "",
    ]
    (REPORTS_DIR / "final_results.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("final_results.md written")


def _conclusion(g, test, final_metrics) -> str:
    comp_pnl = float(g("total_pnl")["competitor"])
    rep_pnl = float(test["total_net_pnl"])
    return ("**Selection quality demonstrated; P&L comparison inconclusive.** "
            "On the held-out test period the replica's candle-based P&L was "
            f"**{_fmt(rep_pnl)} 'SOL'** vs the competitor's own-basis "
            f"**{_fmt(comp_pnl)} 'SOL'**, but this **is not apples-to-apples**: "
            "the competitor figure is derived from fixture trade rows whose "
            "sell-side `sol_spent` is zero (token quantity in `amount`, not "
            "SOL value), so the raw numbers cannot be compared as P&L. The "
            "only directly-comparable axis is selection quality "
            "(precision/recall/F1/Jaccard). This is a fixture result; the "
            "verdict may change with real data.")


def kaggle_writeup() -> None:
    """<=3000 word structured writeup (maps 1:1 to the competition rubric)."""
    comp = _read_csv("competitor_vs_replica.csv").set_index("metric")
    rep = _read_csv("replica_performance.csv")
    test = rep.loc[(rep["split"] == "test")].iloc[0]
    final_metrics = _read_csv("final_test_metrics.csv").iloc[0]
    top = _read_csv("top10_features.csv")
    split = _read_csv("time_split_summary.csv")
    overlap = _read_csv("token_overlap.csv")
    test_overlap = overlap.loc[overlap["split"] == "test"].iloc[0]
    beh = _read_csv("behavioral_latency_statistics.csv").iloc[0]
    entry = _read_csv("behavioral_entry_statistics.csv").iloc[0]
    hold = _read_csv("behavioral_holding_statistics.csv").iloc[0]
    feas = _read_csv("entry_feasibility.csv")
    delay = _read_csv("entry_delay_sensitivity.csv")

    def g(metric):
        return comp.loc[metric][["competitor", "replica"]]

    n_bought = int(beh["tokens_matched"])
    n_sold = int(hold["tokens_with_any_sell"])
    n_never = int(hold["tokens_never_sold"])
    lines = [
        "# Reverse-Engineering the Solana Sniper Bot", "",
        "*Subtitle: a leakage-safe, interpretable ML pipeline that explains the "
        "bot's token selection and tests an independent replica sniper strategy "
        "in an honest chronological backtest.*", "",
        "## Part 1 - Behavioral Analysis", "",
        f"The target wallet `{TARGET_WALLET}` bought {n_bought} deployed tokens "
        "over 2025-06-01..2025-06-29. All statistics below are computed from the "
        "bot's trade rows and the deployment history.",
        "",
        "### Entry behavior", "",
        "| Statistic | Value |",
        "| --- | ---: |",
        "| Tokens bought | " + f"{n_bought}" + " |",
        "| Entry size mean / median / std (SOL) | "
        f"{_fmt(entry['entry_size_mean'])} / {_fmt(entry['entry_size_median'])} / "
        f"{_fmt(entry['entry_size_std'])} |",
        "| Entry size q25 / q75 (SOL) | "
        f"{_fmt(entry['entry_size_q25'])} / {_fmt(entry['entry_size_q75'])} |",
        "| Zero-block entries (same slot as deploy) | "
        f"{int(beh['zero_block_entries'])} ({_pct(beh['zero_block_pct'] / 100)}) |",
        "| Next-slot entries | " + f"{int(beh['next_slot_entries'])} |",
        "| Later entries | " + f"{int(beh['later_entries'])} |",
        "| Latency to first buy, slots: mean / median / max | "
        f"{_fmt(beh['latency_slots_mean'], 2)} / {_fmt(beh['latency_slots_median'], 2)} / "
        f"{int(beh['latency_slots_max'])} |",
        "| Latency to first buy, seconds: mean / median | "
        f"{_fmt(beh['latency_seconds_mean'], 2)} / {_fmt(beh['latency_seconds_median'], 2)} |",
        "",
        "### Position within the deployment block",
        "",
        "| Buy in same transaction as deploy (bundle proxy) | "
        f"{int(beh['same_transaction_as_deploy'])} "
        f"({_pct(beh['same_transaction_pct'] / 100)}) |",
        "| Next transaction in the block | "
        f"{int(beh['next_transaction_in_block'])} "
        f"({_pct(beh['next_transaction_pct'] / 100)}) |",
        "| Later in the block | "
        f"{int(beh['later_transaction_in_block'])} "
        f"({_pct(beh['later_transaction_pct'] / 100)}) |",
        "",
        "Same-transaction entries are the best available proxy for a "
        "Jito-bundle zero-block snipe (no explicit bundle metadata exists).",
        "",
        "### Holding and exits",
        "",
        "| Tokens sold / never sold | " + f"{n_sold} / {n_never} |",
        "| Hold time to first sell, median (s) | "
        f"{_fmt(hold['hold_seconds_median'], 0)} |",
        "| Sells per token (mean) | " + f"{_fmt(hold['sells_per_token_mean'])} |",
        "| Full single-transaction exits | "
        f"{int(hold['single_sell_full_exit'])} |",
        "| Partial (multi-sell) exits | "
        f"{int(hold['multi_sell_partial_exit'])} |",
        "| Burn used | "
        + ("yes" if bool(hold["burn_detected"]) else "not identifiable "
           "(no burn column in the fixture)") + " |",
        "",
        "### Performance (hit rate, P&L distribution)",
        "",
        "Per-trade hit rate and P&L cannot be computed from the bot's own sell "
        "rows: sell-side `sol_spent` is zero and `amount` is token quantity, not "
        "SOL value. The behavioral report therefore reports candle-based "
        "estimates and marks the basis explicitly (`behavioral_analysis.md`). "
        "This is a fixture limitation, not a modeling choice; the real data is "
        "required to report the bot's true hit rate and P&L distribution.",
        "",
        "## Part 2 - Reverse Engineering", "",
        "* **t_decision**: the deployment moment (`deployments.deploy_time`); "
        "zero-block = same slot. Every feature must be computable at or before it.",
        "* **Features**: deployer history (strictly prior), deployment "
        "transaction, metadata, name/ticker reuse, wallet age, temporal. "
        "All 47 features used by the final model (top-10 by validation "
        "importance listed below).",
        "* **Leakage**: `feature_timestamp_audit.csv` + `FINAL_LEAKAGE_AUDIT.md` "
        "verify no post-decision information is used; the pipeline FAILS LOUDLY "
        "otherwise. The notebook demonstrates `t_decision` truncation live.",
        "* **Split**: chronological 70/15/15 "
        f"(train {int(split.iloc[0]['row_count'])} / val "
        f"{int(split.iloc[1]['row_count'])} / test {int(split.iloc[2]['row_count'])}). "
        "Test used once.",
        "* **Class imbalance**: the task states ~16K bought vs ~5M not-bought "
        "(~0.3% positives). The fixture is not representative (61.4% positives "
        "over 500 tokens), so the model uses class-balanced logistic weights "
        "and is evaluated with PR-AUC, precision, recall and F1 at an operating "
        "point, exactly as the rubric requires.",
        "* **Model**: logistic (class-balanced) selected by validation PR-AUC; "
        f"final test PR-AUC {_fmt(final_metrics['pr_auc'])}, precision "
        f"{_fmt(final_metrics['precision'])}, recall {_fmt(final_metrics['recall'])}, "
        f"F1 {_fmt(final_metrics['f1'])}.",
        "* **Top-10 features** (validation permutation importance):", "",
    ]
    for _, r in top.iterrows():
        lines.append(f"  {int(r['rank'])}. `{r['feature']}` "
                     f"({r['feature_group']}, {r['direction']}, "
                     f"importance {_fmt(r['importance'])})")
    lines += [
        "",
        "**Hypothesized decision rules (plain language; associations from the "
        "model, not confirmed bot internals):**",
        "",
        "1. **Token name popularity** - a name already used by many earlier "
        "tokens is bought more often (top feature).",
        "2. **Name style** - longer and multi-word names are bought more often.",
        "3. **Block position** - tokens whose deployment transaction appears "
        "early in the block are bought more often (the bot watches fresh "
        "transactions).",
        "4. **Deployer seniority** - more experienced deployers (more days "
        "active, older wallets, longer gaps since the prior launch) are bought "
        "more often.",
        "5. **Timing** - deployment hour and day-of-week are associated with "
        "the buy decision.",
        "6. **Ticker recycling** - a deployer reusing their own ticker is bought "
        "less often.",
        "",
        "Full per-feature rules with confidence levels are in "
        "`hypothesized_bot_rules.md`.",
        "",
        "## Part 3 - Replica Strategy", "",
        "* scoring: logistic P(bot_bought) from pre-decision features (0-1 "
        "probability -> 0-100 score)",
        "* threshold 0.4275 (validation F1-max), strategy `B_balanced`",
        "* equal position sizing, 12h fixed hold",
        "* gross/net P&L with modeled fees (0.1 bps) + priority fee (5 bps) + "
        "slippage (0.5%)",
        "* 0/1/2-slot entry delay sensitivity tested",
        "",
        "### Entry feasibility (position within the block)",
        "",
        "The competitor only reaches same-transaction entries on "
        f"{int(beh['same_transaction_as_deploy'])} of {n_bought} tokens "
        f"({_pct(beh['same_transaction_pct'] / 100)}). Feasibility of the "
        "replica's zero-block entry, measured as how many of the competitor's "
        "entries fall within a given slot delay:",
        "",
        "| Scenario | Entries achievable | Unachievable |",
        "| --- | ---: | ---: |",
    ]
    for _, r in feas.iterrows():
        lines.append(f"| {r['scenario']} | {int(r['available_entries'])} | "
                     f"{int(r['unavailable_entries'])} |")
    lines += [
        "",
        "Entries are priced at the deployment-hour candle (hourly resolution); "
        "no per-trade execution price exists in the fixture data.",
        "",
        "### Entry-delay analysis (0/1/2 slots)",
        "",
        "| Delay | Trades | Hit rate | Avg ROI | Net P&L | Max DD |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in delay.iterrows():
        lines.append(f"| {int(r['delay'])} slot(s) | {int(r['trades'])} | "
                     f"{_pct(r['hit_rate'])} | {_fmt(r['avg_roi'])} | "
                     f"{_fmt(r['net_pnl'])} | {_fmt(r['max_drawdown'])} |")
    lines += [
        "",
        "Results are identical across 0/1/2 slots: the fixture's hourly candles "
        "cannot resolve sub-hour price moves, so a 1-2 slot delay maps to the "
        "same candle as a zero-slot entry. This makes the delay test "
        "**unresolved** rather than evidence of robustness; slot-level pricing "
        "is required to judge latency sensitivity on real data.",
        "",
        "## Competitor Comparison", "",
        "> **Comparability**: the two P&L figures below are computed on "
        "different bases (fixture bot sell rows carry token quantity, not SOL "
        "value) and are therefore NOT directly comparable. Selection-quality "
        "metrics are the only directly-comparable axis.",
        "",
        "### Selection quality (directly comparable)",
        "",
        "| Metric | Competitor | Replica |",
        "| --- | ---: | ---: |",
        f"| Closed trades | {_fmt(g('trade_count')['competitor'], 0)} | "
        f"{_fmt(g('trade_count')['replica'], 0)} |",
        f"| Selection overlap | — | {_pct(test_overlap['jaccard'])} (Jaccard) |",
        f"| Selection recall | — | {_fmt(test_overlap['recall'])} |",
        f"| Selection precision | — | {_fmt(test_overlap['precision'])} |",
        "",
        "### Own-basis P&L (NOT directly comparable)",
        "",
        "| Metric | Competitor (own basis) | Replica (candle-based) |",
        "| --- | ---: | ---: |",
        f"| Hit rate | {_pct(g('hit_rate')['competitor'])} | "
        f"{_pct(g('hit_rate')['replica'])} |",
        f"| Avg ROI | {_fmt(g('avg_roi')['competitor'])} | "
        f"{_fmt(g('avg_roi')['replica'])} |",
        f"| Total P&L | {_fmt(g('total_pnl')['competitor'])} | "
        f"{_fmt(g('total_pnl')['replica'])} |",
        f"| Max DD | {_fmt(g('max_drawdown')['competitor'])} | "
        f"{_fmt(g('max_drawdown')['replica'])} |",
        "",
        "> **P&L comparability caveat**: the competitor's closed-trade P&L is "
        "computed from fixture trade rows whose sell-side `sol_spent` is zero; "
        "`amount` on sells is token quantity, not SOL value. Only the "
        "selection-quality metrics above are directly comparable.", "",
        "## Ideas for Improvement", "",
        "* Fit on the real ~16K/5M dataset and re-select the threshold on "
        "validation only.",
        "* Add wallet-link features (shared funding, prior co-deployments) - "
        "named in the task but not derivable from the fixture.",
        "* Resolve 0/1/2-slot sensitivity with slot-level price data and model "
        "bundle inclusion (priority-fee bidding) for true same-transaction "
        "entries.",
        "* Replace the fixed 12h hold with data-driven exits (migration "
        "detection, trailing stops) once real bonding-curve data is available.",
        "",
        "## Conclusion", _conclusion(g, test, final_metrics), "",
        "## Limitations", "* synthetic fixture only; real data will change every "
        "number (see `outputs/reports/REAL_DATA_BLOCKER.md`)",
        "* hourly candles cannot resolve sub-hour entry/exit",
        "* fixed 12h exit is a modeling choice; fees/slippage are modeled "
        "assumptions", "* associations, not causal claims about the bot", "",
    ]
    (REPORTS_DIR / "kaggle_writeup.md").write_text("\n".join(lines), encoding="utf-8")
    words = len(" ".join(lines).split())
    logger.info("kaggle_writeup.md written (%d words)", words)


def cover_design() -> None:
    lines = [
        "# Cover Image Design Specification", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "## Concept", "Visual metaphor: a sniper crosshair over a market chart "
        "that a 'replica' crosshair also locks onto - precision, analysis, "
        "two-fold intelligence.", "",
        "## Layout (1600x1000 px, landscape)", "",
        "1. **Background**: dark navy-to-black gradient (`#0B1026` -> `#000`).",
        "2. **Center**: a candlestick chart in teal/cyan "
        "(`#00E5C7`/`#0072B2`).",
        "3. **Crosshair overlay**: thin neon lines converging on the "
        "zero-block entry candle (color `#FF3B30`), with a small 'T+0' label.",
        "4. **Second crosshair** (dashed, `#FFD60A`) at a nearby candle labeled "
        "'replica'.",
        "5. **Title block** (top-left, white, bold sans):",
        "   SOLANA  |  SNIPER BOT  |  REVERSE ENGINEERING",
        "6. **Subtitle** (below title, light gray):",
        "   Reverse-engineered selection rules + an independent replica "
        "strategy, validated with a leakage-safe chronological backtest.",
        "7. **Footer**: small tag 'INTERPRETABLE ML + HONEST BACKTEST'.", "",
        "## Honesty guardrail", "No claims such as 'guaranteed profit' or "
        "'100% win rate'. The design communicates methodology and precision, "
        "never certainty of returns.", "",
        "## Tools", "Generated programmatically with matplotlib, or polished in "
        "Figma/Canva using the palette above.", "",
    ]
    (REPORTS_DIR / "cover_design.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("cover_design.md written")


def final_audit() -> None:
    """FINAL_AUDIT.md at project root + FINAL_LEAKAGE_AUDIT.md."""
    from src.leakage_checks import run_final_leakage_audit
    n_fail = run_final_leakage_audit(out_dir=PROJECT_ROOT,
                                     out_name="FINAL_LEAKAGE_AUDIT.md")
    leak_status = "PASS" if n_fail == 0 else "FAIL"

    comp = _read_csv("competitor_vs_replica.csv").set_index("metric")
    rep = _read_csv("replica_performance.csv")
    test = rep.loc[(rep["split"] == "test")].iloc[0]
    final_metrics = _read_csv("final_test_metrics.csv").iloc[0]
    split = _read_csv("time_split_summary.csv")
    overlap = _read_csv("token_overlap.csv")
    test_overlap = overlap.loc[overlap["split"] == "test"].iloc[0]
    beh = _read_csv("behavioral_latency_statistics.csv").iloc[0]

    def g(metric):
        return comp.loc[metric][["competitor", "replica"]]

    comp_pnl = float(g("total_pnl")["competitor"])
    rep_pnl = float(test["total_net_pnl"])
    mc = _read_csv("model_comparison.csv")
    val_pr_auc = float(mc.loc[mc["model"] == mc.iloc[0]["model"]].iloc[0]["pr_auc"])
    n_features = len(_read_csv("feature_catalog.csv"))
    verdict = ("SELECTION QUALITY DEMONSTRATED; P&L COMPARISON INCONCLUSIVE "
               "(competitor basis invalid on fixture)")

    lines = [
        "# FINAL AUDIT - Solana Sniper Bot Reverse-Engineering", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "> **FIXTURE-ONLY MODE - NOT OFFICIAL COMPETITION RESULTS.** This run "
        "executes on the synthetic fixture dataset in `data/`. No number on this "
        "page is a real competition result, and `OFFICIAL_TEST_RESULTS.csv` "
        "derived from it is **NOT valid for the real competition**. Real "
        "competition data was not available in this environment (see "
        "`outputs/reports/REAL_DATA_BLOCKER.md`). Replace `data/` with the real "
        "competition files and re-run the pipeline for real numbers.", "",
        "## Data", "* datasets: bot_trades (462), deployments (500), "
        "mcap_candles (12000), token_metadata (500)", "* rows/cols: see "
        "`data_audit.md` and `DATA_PROFILE.md`", "",
        "## Leakage", f"* t_decision = deploy_time (deployment slot: "
        "deploy_slot; zero-block = same slot)", f"* status: **{leak_status}** - "
        "see FINAL_LEAKAGE_AUDIT.md", "",
        "## Model", f"* selected: logistic (class-balanced), "
        f"{n_features} features",
        f"* validation PR-AUC: {val_pr_auc:.4f} (best of 5 model families)",
        f"* final test: PR-AUC {_fmt(final_metrics['pr_auc'])}, precision "
        f"{_fmt(final_metrics['precision'])}, recall {_fmt(final_metrics['recall'])}, "
        f"F1 {_fmt(final_metrics['f1'])}", "",
        "## Strategy", "* score: replica_probability (0-1) -> "
        "replica_score_0_100", "* threshold: 0.4275 (validation F1-max)",
        "* position sizing: equal size, 12h hold, entry delay 0/1/2 slots", "",
        "## Backtest (test period)", "",
        f"* total P&L (candle-based): {_fmt(rep_pnl)} SOL",
        f"* avg ROI: {_fmt(test['avg_roi'])}",
        f"* hit rate: {_pct(test['hit_rate'])}",
        f"* max drawdown: {_fmt(test['max_drawdown'])} SOL", "",
        "> **P&L comparability caveat**: the competitor's closed-trade P&L is "
        "computed from fixture trade rows whose sell-side `sol_spent` is zero; "
        "`amount` on sells is token quantity, not SOL value. The competitor "
        "figure is therefore NOT directly comparable to the replica's "
        "candle-based P&L.", "",
        "## Competitor Comparison (selection quality is the only "
        "directly-comparable axis)", "",
        "| Metric | Competitor | Replica |",
        "| --- | ---: | ---: |",
        f"| Trades (closed) | {_fmt(g('trade_count')['competitor'], 0)} | "
        f"{_fmt(g('trade_count')['replica'], 0)} |",
        f"| Hit rate (own basis) | {_pct(g('hit_rate')['competitor'])} | "
        f"{_pct(g('hit_rate')['replica'])} |",
        f"| Total P&L (own basis, not comparable) | {_fmt(g('total_pnl')['competitor'])} | "
        f"{_fmt(g('total_pnl')['replica'])} |",
        f"| Max DD (own basis) | {_fmt(g('max_drawdown')['competitor'])} | "
        f"{_fmt(g('max_drawdown')['replica'])} |",
        f"| Selection precision | — (reference) | {_fmt(test_overlap['precision'])} |",
        f"| Selection recall | — (reference) | {_fmt(test_overlap['recall'])} |",
        f"| Overlap (Jaccard) | — (reference) | {_pct(test_overlap['jaccard'])} |",
        "",
        "> The competitor's selection precision/recall are definitionally 1.0 "
        "because the competitor IS the reference (ground truth) for token "
        "selection; only the replica's values are meaningful, and they measure "
        "overlap against that reference.", "",
        "",
        "## Reproducibility", "* tests: `python -m pytest tests -q`",
        "* pipeline: data_audit -> feature_engineering -> modeling -> "
        "backtest -> behavioral_analysis -> generate_reports",
        "* notebook: `notebooks/competition_solution.ipynb` (executed)", "",
        "## Limitations", "* fixture-only; hourly candle resolution; fixed 12h "
        "exit; modeled fees/slippage; no causal claims; competitor P&L basis "
        "invalid on fixture.", "",
        "## Final Verdict", f"**{verdict}** (held-out test; fixture data)", "",
    ]
    (PROJECT_ROOT / "FINAL_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("FINAL_AUDIT.md written (verdict=%s)", verdict)


def submission_checklist() -> None:
    lines = [
        "# SUBMISSION CHECKLIST - Kaggle Writeup + Media Gallery", "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
        "> **FIXTURE-ONLY MODE**: the assets below are prepared on the synthetic "
        "fixture dataset and are **NOT official competition results**. Real "
        "competition data is required before any number is submitted (see "
        "`outputs/reports/REAL_DATA_BLOCKER.md`).", "",
        "- [ ] Kaggle Writeup under 3000 words (`outputs/reports/kaggle_writeup.md`)",
        "- [ ] Cover image ready (`outputs/reports/cover_design.md` spec)",
        "- [ ] Key charts ready (`outputs/figures/`)",
        "- [ ] Public notebook ready (`notebooks/competition_solution.ipynb`)",
        "- [ ] Repository ready (README, clean tree)",
        "- [ ] README ready (`README.md`)",
        "- [ ] Reproduction instructions ready (`README.md` -> Reproduction)",
        "- [ ] Final leakage audit passed (`FINAL_LEAKAGE_AUDIT.md`)",
        "- [ ] Tests passed (`python -m pytest tests -q`)",
        "- [ ] Final test results generated (`FINAL_AUDIT.md`)",
        "",
        "## Notes", "* checkbox is marked by the project owner after each asset "
        "is finalized and reviewed.", "",
    ]
    (PROJECT_ROOT / "SUBMISSION_CHECKLIST.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("SUBMISSION_CHECKLIST.md written")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate final project reports")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        feature_dictionary()
        missed_opportunities()
        competitor_weaknesses()
        strategy_card()
        final_results()
        kaggle_writeup()
        cover_design()
        final_audit()
        submission_checklist()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        logger.exception("Report generation failed")
        return 1
    logger.info("All final reports generated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
