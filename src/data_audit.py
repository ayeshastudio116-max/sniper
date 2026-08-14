"""PHASE 1 - Dataset Inspection & Audit.

Runs the full data-quality / schema / leakage audit and writes:

  outputs/tables/data_dictionary.csv
  outputs/tables/leakage_audit.csv
  outputs/tables/t_decision_definition.csv
  outputs/tables/join_relationships.csv
  outputs/tables/bot_buy_deployment_match.csv
  outputs/tables/part1_initial_statistics.csv
  outputs/figures/deployment_activity.png
  outputs/reports/data_audit.md

Usage:
    python -m src.data_audit            # audit ./data
    python -m src.data_audit --data path/to/data

The module is deliberately schema-agnostic: column roles are *detected from the
data* (pubkey-ness, value ranges, name hints) and every automatic decision is
logged and written to the report. Nothing here requires a hard-coded schema.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless-safe figure generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data_loader as dl
from src.config import (
    DATA_DIR, FIGURES_DIR, REPORTS_DIR, TABLES_DIR,
    TARGET_WALLET, KEY_OVERLAP_SAMPLE_ROWS, PROFILE_SAMPLE_ROWS, relpath,
)
from src.validation import coerce_datetime

logger = logging.getLogger("data_audit")

# --------------------------------------------------------------------------- #
# Column-role heuristics (name-based; combined with data-driven checks)
# --------------------------------------------------------------------------- #
NAME_HINTS = {
    "mint": "token mint (token address) - on pump.fun, unique per token deploy",
    "token": "token address",
    "creator": "deployer / creator wallet",
    "deployer": "deployer wallet",
    "dev": "developer wallet (deployer)",
    "authority": "account authority",
    "signature": "transaction signature",
    "tx": "transaction identifier",
    "signer": "transaction signer wallet",
    "buyer": "buyer wallet",
    "trader": "trader wallet",
    "seller": "seller wallet",
    "from": "sender wallet",
    "to": "receiver wallet",
    "wallet": "wallet address",
    "slot": "Solana slot (block number)",
    "block": "Solana block/slot number",
    "ts": "unix timestamp",
    "time": "timestamp",
    "date": "date/time",
    "price": "price (post-deployment - outcome only)",
    "mcap": "market cap (post-deployment - outcome only)",
    "marketcap": "market cap (post-deployment - outcome only)",
    "buy": "buy-related quantity/amount",
    "sell": "sell-related quantity/amount",
    "amount": "transaction amount",
    "value": "transaction value",
    "fee": "transaction fee",
    "priority": "priority fee",
    "bundle": "bundle / tip related field",
    "dev_buy": "developer buy in deployment transaction",
    "supply": "token supply",
    "name": "token name",
    "symbol": "token ticker",
    "ticker": "token ticker",
    "website": "token website link",
    "twitter": "token Twitter/X link",
    "x_": "token Twitter/X link",
    "telegram": "token Telegram link",
    "social": "social link",
    "migrat": "migration status/outcome (post-deployment)",
    "outcome": "outcome label (post-deployment)",
    "return": "return / P&L (post-deployment - outcome only)",
    "pnl": "P&L (post-deployment - outcome only)",
    "bot": "bot-related field (outcome if it records the bot's own action)",
}

OUTCOME_KEYWORDS = ("price", "mcap", "marketcap", "migrat", "outcome", "return", "pnl",
                    "market_cap", "volume", "holder", "supply", "reserve", "curve",
                    "marketcap", "market_cap")


def describe_column(col: str) -> str:
    """Best-effort description from column name. Never fabricates meaning."""
    lowered = col.lower()
    if lowered in NAME_HINTS:
        return NAME_HINTS[lowered]
    for key, desc in NAME_HINTS.items():
        if key and key != "mint" and key in lowered:
            return f"column name contains '{key}' → {desc}"
    return "Meaning not established from data - requires manual inspection"


def classify_availability(col: str, profile_row: pd.Series) -> tuple[str, str, str]:
    """Classify (usable_at_t_decision, reason, notes) for one column.

    Returns (usable, reason, notes). ``usable`` is one of YES / NO / CONDITIONAL.
    """
    lowered = col.lower()

    # Post-deployment derived fields -> never entry features.
    if any(k in lowered for k in ("post_deploy", "post_launch", "after_", "_after",
                                  "future", "subsequent", "subseq", "later",
                                  "next_slot", "next_block")):
        return ("NO", "column name indicates post-deployment information", "entry features only")

    # Outcome / post-deployment derived fields -> never entry features.
    if any(k in lowered for k in OUTCOME_KEYWORDS):
        return ("NO", "post-deployment derived (price/mcap/outcome/volume)", "outcome only")

    if any(k in lowered for k in ("migrat", "graduat", "raydium", "pump_swap")):
        return ("NO", "migration is a post-deployment outcome", "outcome only")

    # Deployment-event / metadata available at t_decision.
    if lowered in {"mint", "token", "token_address", "mint_address", "name", "symbol",
                   "ticker", "description", "uri", "image", "website", "twitter",
                   "telegram", "social", "url", "metadata"}:
        return ("YES", "present in the deployment event / token metadata", "")

    if any(k in lowered for k in ("dev_buy", "dev_buy_amount", "creator_buy")):
        return ("YES", "dev-buy is part of the deployment transaction", "")

    if any(k in lowered for k in ("priority_fee", "cu_price", "tip", "bundle", "jito")):
        return ("YES", "fees/bundle are fixed inside the deployment transaction", "")

    # Deployer / wallet history -> only prior records are usable.
    if any(k in lowered for k in ("deployer", "creator", "dev", "wallet", "signer",
                                  "buyer", "trader", "seller", "from", "to", "owner",
                                  "authority", "pubkey", "address")):
        return ("CONDITIONAL", "wallet identity usable, but history features must be "
                "truncated at t_decision", "deployer-history features: strict truncation required")

    # Time / slot fields -> usable as timing features, but only up to t_decision.
    if any(k in lowered for k in ("slot", "block", "ts", "time", "date", "timestamp")):
        return ("CONDITIONAL", "timing field usable only for values <= t_decision", "")

    if any(k in lowered for k in ("signature", "tx", "txid", "tx_hash")):
        return ("YES", "transaction identifier known at the moment the tx exists", "")

    # Amounts/fees inside the deployment tx are known at t_decision.
    if any(k in lowered for k in ("amount", "value", "fee", "supply", "cost")):
        return ("CONDITIONAL", "amount field: usable only if it belongs to the "
                "deployment transaction", "verify the owning transaction before using")

    if profile_row.get("is_pubkey_like", False):
        return ("CONDITIONAL", "wallet/account address - usable as identity; history must "
                "be truncated at t_decision", "manual role check required")

    return ("CONDITIONAL", "role not established from data - manual review required", "")


def to_md_table(df: pd.DataFrame, max_rows: int = 200) -> str:
    """Render a DataFrame as a markdown table without extra dependencies."""
    if df is None or len(df) == 0:
        return "*(empty)*"
    df = df.head(max_rows)
    cols = [str(c) for c in df.columns]
    rows = [[str(v) if v is not None and not pd.isna(v) else "" for v in r] for r in df.itertuples(index=False, name=None)]
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    sep = "|" + "|".join("-" * w for w in widths) + "|"
    head = "|" + "|".join(c.ljust(w) for c, w in zip(cols, widths)) + "|"
    body = ["|" + "|".join(r[i].ljust(w) for i, w in enumerate(widths)) + "|" for r in rows]
    return "\n".join([head, sep] + body)


# --------------------------------------------------------------------------- #
# Dataset role detection (data-driven)
# --------------------------------------------------------------------------- #
def detect_role(path: Path, df: pd.DataFrame, profile: pd.DataFrame) -> str:
    """Guess a dataset's role from its columns. Logged, not authoritative."""
    cols = set(df.columns)
    lowered = {c.lower() for c in cols}
    name = path.name.lower()

    has_mint = any(k in lowered for k in ("mint", "token", "token_address", "token_mint"))
    has_deployer = any(k in lowered for k in ("deployer", "creator", "authority"))
    has_price = any(k in lowered for k in ("price", "mcap", "marketcap", "market_cap", "close", "high", "low"))
    has_slot = any("slot" in c for c in lowered) or any("block" in c for c in lowered)
    has_tx = any(k in lowered for k in ("signature", "tx_hash", "tx", "transaction"))
    pubkey_cols = profile.loc[profile["is_pubkey_like"], "column"].tolist()

    if "deploy" in name or "create" in name or "mint" in name:
        if has_mint and (has_deployer or len(pubkey_cols) >= 2):
            return "token_deployments"
    if any(k in name for k in ("candle", "price", "mcap", "market")):
        if has_price or has_mint:
            return "price_candles"
    if any(k in name for k in ("trade", "swap", "buy", "sell", "tx", "transfer")):
        if has_mint or has_tx:
            return "trades"
    if any(k in name for k in ("metadata", "token_info", "info")):
        return "token_metadata"
    if any(k in name for k in ("wallet", "account")):
        return "wallets"
    if "bot" in name:
        return "bot_trades"
    if has_mint and has_price:
        return "token_prices"
    return "unclassified"


# --------------------------------------------------------------------------- #
# Join-key / relationship discovery
# --------------------------------------------------------------------------- #
def candidate_keys(profile: pd.DataFrame) -> list[str]:
    """Columns plausibly usable as join keys (pubkeys, slots, signatures)."""
    keys = []
    for _, r in profile.iterrows():
        c = r["column"]
        if r["is_pubkey_like"]:
            keys.append(c)
            continue
        lowered = c.lower()
        if any(k in lowered for k in ("slot", "block", "signature", "tx_hash", "txid")):
            keys.append(c)
    return keys


def _sample_values(path: Path, col: str, n: int = KEY_OVERLAP_SAMPLE_ROWS) -> set[str]:
    df = dl.read_sample(path, n=n)
    if col not in df.columns:
        return set()
    return {str(v) for v in df[col].dropna().unique()}


def discover_joins(infos: dict[Path, dict[str, Any]]) -> pd.DataFrame:
    """Discover plausible joins between every pair of datasets.

    A join is proposed when two files share a candidate key column *by name*
    and their sampled values overlap significantly. Multiplicity is inferred
    from duplicate counts on the key in each file.
    """
    paths = [p for p in infos if isinstance(p, Path)]
    rows = []
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            keys_a = set(candidate_keys(infos[a]["profile"]))
            keys_b = set(candidate_keys(infos[b]["profile"]))
            shared = keys_a & keys_b
            for key in sorted(shared):
                va = _sample_values(a, key)
                vb = _sample_values(b, key)
                if not va or not vb:
                    continue
                overlap = len(va & vb)
                recall_a = overlap / max(1, len(va))   # share of A's values found in B
                recall_b = overlap / max(1, len(vb))
                if max(recall_a, recall_b) >= 0.001:   # at least a trace of overlap
                    df_a = dl.read_sample(a, n=KEY_OVERLAP_SAMPLE_ROWS)
                    df_b = dl.read_sample(b, n=KEY_OVERLAP_SAMPLE_ROWS)
                    dup_a = int(df_a[key].duplicated().sum())
                    dup_b = int(df_b[key].duplicated().sum())
                    card = ("many-to-many" if dup_a and dup_b else
                            "one-to-many" if dup_b else
                            "many-to-one" if dup_a else "one-to-one")
                    rows.append({
                        "dataset_a": a.name, "dataset_b": b.name,
                        "join_key": key,
                        "overlap_values": overlap,
                        "recall_a": round(recall_a, 4),
                        "recall_b": round(recall_b, 4),
                        "cardinality_guess": card,
                        "note": "cardinality inferred from sample duplicate counts",
                    })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# t_decision identification
# --------------------------------------------------------------------------- #
def identify_t_decision(deploy_file: Path, df: pd.DataFrame, profile: pd.DataFrame) -> dict[str, Any]:
    """Identify the deployment time & slot columns and define t_decision.

    We inspect candidate timestamp and slot columns (value ranges + names) and
    pick the *deployment event* timestamp. The full candidate list is written
    to the t_decision table so nothing is chosen silently.
    """
    candidates = []
    for _, r in profile.iterrows():
        c, dtype = r["column"], str(r["dtype"])
        lowered = c.lower()
        kind = None
        if "slot" in lowered:
            kind = "slot"
        elif "time" in lowered or "ts" in lowered or "date" in lowered or "at" in lowered:
            kind = "timestamp"
        elif "date" in dtype or "time" in dtype:
            kind = "timestamp"
        elif pd.api.types.is_numeric_dtype(df[c]):
            med = float(pd.to_numeric(df[c], errors="coerce").median())
            if 1e8 <= med <= 1e12:
                kind = "timestamp_or_slot"
        if kind:
            candidates.append({"column": c, "kind_hint": kind, "dtype": dtype,
                               "min": r["min_val"], "max": r["max_val"]})

    cand_df = pd.DataFrame(candidates)

    def pick(col_name: str, kind: str) -> None:
        pass

    # Preference: a column whose name clearly says deployment time.
    deploy_time = deploy_slot = None
    for _, r in cand_df.iterrows():
        lc = r["column"].lower()
        if r["kind_hint"] == "timestamp" and ("deploy" in lc or "create" in lc):
            deploy_time = r["column"]
        if r["kind_hint"] == "slot" and ("deploy" in lc or "create" in lc):
            deploy_slot = r["column"]
    if deploy_time is None:
        for _, r in cand_df.iterrows():
            if r["kind_hint"] == "timestamp":
                deploy_time = r["column"]
                break
    if deploy_slot is None:
        for _, r in cand_df.iterrows():
            if r["kind_hint"] == "slot":
                deploy_slot = r["column"]
                break

    definition = {
        "dataset": deploy_file.name,
        "deploy_time_column": deploy_time or "NONE FOUND",
        "deploy_slot_column": deploy_slot or "NONE FOUND",
        "t_decision_definition": (
            f"t_decision = the moment of token deployment, identified by "
            f"column '{deploy_time or '?'}' (and slot '{deploy_slot or '?'}'). "
            "Features must be computable at or before this instant."
        ),
        "candidate_columns": cand_df.to_dict("records") if len(cand_df) else [],
    }
    return definition


def pick_col(df: pd.DataFrame, *names: str) -> str | None:
    """Find a column by exact name match, then by substring match."""
    if df is None or len(df.columns) == 0:
        return None
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return c
    for n in names:
        for c in df.columns:
            if n.lower() in c.lower():
                return c
    return None


# --------------------------------------------------------------------------- #
# Deployment statistics
# --------------------------------------------------------------------------- #
def deployment_stats(df: pd.DataFrame, time_col: str | None, slot_col: str | None,
                     mint_col: str, deployer_col: str | None) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    stats["total_deployments"] = int(len(df))
    stats["unique_tokens"] = int(df[mint_col].nunique())
    if deployer_col:
        stats["unique_deployers"] = int(df[deployer_col].nunique())
        stats["missing_deployers"] = int(df[deployer_col].isna().sum())
    if time_col and time_col in df.columns:
        t = coerce_datetime(df[time_col])
        stats["time_range"] = (str(t.min()), str(t.max()))
        stats["missing_timestamps"] = int(t.isna().sum())
        stats["deploys_per_day"] = int(len(df) / max(1.0, (t.max() - t.min()).total_seconds() / 86400))
        stats["time_scope"] = "computed on profiled sample (value-range statistics only)"
    if slot_col and slot_col in df.columns:
        s = df[slot_col]
        stats["slot_range"] = (int(s.min()), int(s.max()))
        stats["missing_slots"] = int(s.isna().sum())
    stats["duplicate_rows"] = int(df.duplicated().sum())
    stats["duplicate_tokens"] = int(df[mint_col].duplicated().sum())
    return stats


def deployment_activity_chart(df: pd.DataFrame, time_col: str, out_path: Path) -> None:
    """Daily + hourly deployment volume figure."""
    t = coerce_datetime(df[time_col])
    t = t.dropna()
    if t.empty:
        logger.warning("No valid deployment timestamps for activity chart.")
        return
    day = t.dt.date
    per_day = day.value_counts().sort_index()
    per_hour = t.dt.hour.value_counts().sort_index()

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    axes[0].bar(per_day.index.astype(str), per_day.values, color="#1f77b4")
    axes[0].set_title("Token deployments per day")
    axes[0].set_ylabel("count")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].bar(per_hour.index, per_hour.values, color="#2ca02c")
    axes[1].set_title("Token deployments per hour (UTC)")
    axes[1].set_xlabel("hour of day")
    axes[1].set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out_path)


# --------------------------------------------------------------------------- #
# Target-bot identification
# --------------------------------------------------------------------------- #
def find_target_wallet_columns(df: pd.DataFrame, target: str) -> dict[str, int]:
    """Columns whose values equal *target* (full-column vectorized scan)."""
    hits: dict[str, int] = {}
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            n = int((df[col] == target).sum())
            if n:
                hits[col] = n
    return hits


def bot_identification(infos: dict[Path, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Identify the target bot's transactions across all datasets.

    Returns (matched_rows_long, summary). Each matched row gets:
      file, column, plus the token/latency features resolved later.
    """
    records, summary = [], {}
    for path, info in infos.items():
        if not isinstance(path, Path):
            continue
        df = dl.read_sample(path, n=min(2_000_000, info.get("num_rows", 1)))
        for col, count in find_target_wallet_columns(df, TARGET_WALLET).items():
            records.append({"file": path.name, "wallet_column": col,
                            "matches_in_sample": count, "num_rows": info.get("num_rows")})
    matched = pd.DataFrame(records)
    summary = {
        "files_with_target": matched["file"].nunique() if len(matched) else 0,
        "wallet_columns_found": matched["wallet_column"].tolist() if len(matched) else [],
    }
    return matched, summary


def resolve_bot_trades(infos: dict[Path, dict[str, Any]]) -> pd.DataFrame:
    """Load full bot-trade rows (rows where wallet column == TARGET_WALLET).

    Reads the whole file once (required for exact counts) and filters rows where
    any pubkey-like column equals the target wallet.
    """
    frames = []
    for path, info in infos.items():
        if not isinstance(path, Path):
            continue
        df = dl.read_sample(path, n=info.get("num_rows", 1_000_000))
        wallet_cols = [c for c in df.columns
                       if (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]))]
        mask = np.zeros(len(df), dtype=bool)
        for col in wallet_cols:
            mask |= (df[col] == TARGET_WALLET).to_numpy()
        if mask.any():
            sub = df[mask].copy()
            sub.insert(0, "source_file", path.name)
            frames.append(sub)
            logger.info("Bot rows found in %s: %d / %d", path.name, int(mask.sum()), len(df))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Bot-buy <-> deployment matching & initial Part-1 stats
# --------------------------------------------------------------------------- #
def match_bot_buys(bot_df: pd.DataFrame, dep_df: pd.DataFrame,
                   bot_mint_col: str, dep_mint_col: str,
                   bot_slot_col: str | None = None, dep_slot_col: str | None = None,
                   bot_time_col: str | None = None, dep_time_col: str | None = None,
                   bot_txindex_col: str | None = None,
                   dep_txindex_col: str | None = None) -> pd.DataFrame:
    """Match bot transactions to token deployments on the mint key.

    Keeps the FIRST bot transaction per token (its entry). Computes slot and
    time latency relative to deployment, plus the transaction index gap when
    both sides expose one. This is behavioral analysis only - nothing here is
    a model feature.
    """
    keep = [bot_mint_col] + [c for c in (bot_slot_col, bot_time_col, bot_txindex_col)
                             if c and c in bot_df.columns]
    left = bot_df[keep].copy()
    left["_row"] = range(len(left))

    dep_cols = [dep_mint_col] + [c for c in (dep_slot_col, dep_time_col, dep_txindex_col)
                                 if c and c in dep_df.columns]
    right = dep_df[dep_cols].copy()
    rename = {}
    if dep_mint_col == bot_mint_col:
        rename = {c: f"{c}_dep" for c in dep_cols}
        right = right.rename(columns=rename)
        join_right = f"{dep_mint_col}_dep"
    else:
        join_right = dep_mint_col

    merged = left.merge(right, left_on=bot_mint_col, right_on=join_right, how="left")
    matched = merged[merged[join_right].notna()].copy()
    matched = matched.drop_duplicates(subset=bot_mint_col, keep="first")

    def dep_key(c: str | None) -> str | None:
        if c is None:
            return None
        return rename.get(c, c)

    dep_slot_key = dep_key(dep_slot_col)
    if bot_slot_col and dep_slot_key and bot_slot_col in matched and dep_slot_key in matched:
        bs = pd.to_numeric(matched[bot_slot_col], errors="coerce")
        ds = pd.to_numeric(matched[dep_slot_key], errors="coerce")
        matched["slot_latency"] = bs - ds
        matched["zero_block"] = (matched["slot_latency"] == 0)
        matched["entry_same_slot"] = (matched["slot_latency"] == 0)
        matched["entry_next_slot"] = (matched["slot_latency"] == 1)
        matched["entry_later"] = (matched["slot_latency"] > 1)
    dep_time_key = dep_key(dep_time_col)
    if bot_time_col and dep_time_key and dep_time_key in matched:
        bt = coerce_datetime(matched[bot_time_col])
        dt = coerce_datetime(matched[dep_time_key])
        matched["time_latency_s"] = (bt - dt).dt.total_seconds()
    dep_ti_key = dep_key(dep_txindex_col)
    if bot_txindex_col and dep_ti_key and bot_txindex_col in matched and dep_ti_key in matched:
        matched["tx_index_gap"] = (pd.to_numeric(matched[bot_txindex_col], errors="coerce")
                                   - pd.to_numeric(matched[dep_ti_key], errors="coerce"))
    return matched


# --------------------------------------------------------------------------- #
# Main audit orchestration
# --------------------------------------------------------------------------- #
class Audit:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.files: list[Path] = []
        self.infos: dict[Path, dict[str, Any]] = {}
        self.report: list[str] = []

    def _log_ok(self, section: str, note: str = "") -> None:
        self.report.append(f"## {section}\n\n**Status:** OK{(' - ' + note) if note else ''}\n")
        logger.info("Section OK: %s", section)

    def _log_fail(self, section: str, note: str) -> None:
        self.report.append(f"## {section}\n\n**Status:** NOT COMPLETED\n\n{note}\n")
        logger.error("Section NOT COMPLETED: %s (%s)", section, note)

    def run(self) -> None:
        files = dl.find_data_files(self.data_dir)
        self.files = files
        if not files:
            msg = ("No data files found under %s. Download the competition data first:\n"
                   "  python -m kaggle auth login\n"
                   "  python -m kaggle competitions download "
                   "-c solana-sniper-bot-reverse-engineering -p data\n"
                   "  Get-ChildItem data\\*.zip | ForEach-Object { "
                   "Expand-Archive -LiteralPath $_.FullName -DestinationPath data -Force }" % self.data_dir)
            self._log_fail("Dataset Inventory", msg)
            raise FileNotFoundError(msg.replace("\n", " "))

        # 1) Inventory + schemas (metadata-only reads).
        for path in files:
            info: dict[str, Any] = {"path": path, "size_bytes": path.stat().st_size}
            try:
                if dl.is_parquet(path):
                    info.update(dl.parquet_info(path))
                else:
                    info["num_rows"] = dl.row_count(path)
                    head = dl.read_head(path, n=3)
                    info["num_columns"] = head.shape[1]
                    info["column_names"] = list(head.columns)
                    info["column_dtypes"] = {c: str(head[c].dtype) for c in head.columns}
            except Exception as exc:  # noqa: BLE001 - reported loudly, never silent
                logger.exception("Failed to read metadata for %s", path)
                info["error"] = str(exc)
            self.infos[path] = info
        self._log_ok("Dataset Inventory", f"{len(files)} file(s)")

        # 2) Column profiling (capped sample for values, full-series missing%).
        for path in files:
            try:
                df = dl.read_sample(path, n=PROFILE_SAMPLE_ROWS)
                self.infos[path]["sample"] = df
                self.infos[path]["profile"] = dl.profile_columns(df)
                self.infos[path]["role"] = detect_role(path, df, self.infos[path]["profile"])
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to profile %s", path)
                self.infos[path]["error"] = f"profiling failed: {exc}"

        self._inventory_table()
        self._data_dictionary()
        self._t_decision()
        self._joins()
        self._target_bot()
        self._deployment_analysis()
        self._bot_buy_matching_and_stats()
        self._leakage_audit()
        self._report_md()
        logger.info("Audit complete.")

    # -- internal steps ---------------------------------------------------- #
    def _inventory_table(self) -> None:
        rows = []
        for path, info in self.infos.items():
            rows.append({
                "filename": path.name,
                "size_bytes": info["size_bytes"],
                "num_rows": info.get("num_rows", ""),
                "num_columns": info.get("num_columns", ""),
                "role_guess": info.get("role", ""),
                "columns": "; ".join(info.get("column_names", [])),
                "memory_est_bytes": dl.estimate_memory_bytes(
                    info.get("column_dtypes", {}), info.get("num_rows", 0))
                    if info.get("column_dtypes") else "",
                "error": info.get("error", ""),
            })
        pd.DataFrame(rows).to_csv(TABLES_DIR / "dataset_inventory.csv", index=False)
        self._log_ok("Dataset Inventory Table", "outputs/tables/dataset_inventory.csv")

    def _data_dictionary(self) -> None:
        rows = []
        for path, info in self.infos.items():
            profile = info.get("profile")
            if profile is None:
                continue
            for _, r in profile.iterrows():
                usable, reason, notes = classify_availability(r["column"], r)
                rows.append({
                    "dataset": path.name,
                    "column": r["column"],
                    "dtype": r["dtype"],
                    "description": describe_column(r["column"]),
                    "example_value": r["example"],
                    "missing_pct": r["missing_pct"],
                    "usable_at_t_decision": usable,
                    "reason_if_not_usable": reason if usable != "YES" else "",
                    "notes": notes,
                })
        dd = pd.DataFrame(rows)
        dd.to_csv(TABLES_DIR / "data_dictionary.csv", index=False)
        self._log_ok("Data Dictionary", f"{len(dd)} column entries")

    def _t_decision(self) -> None:
        dep_path = None
        for path, info in self.infos.items():
            if info.get("role") == "token_deployments":
                dep_path = path
                break
        if dep_path is None:
            self._log_fail("t_decision Definition",
                           "No dataset classified as token_deployments. Manual review needed.")
            return
        df = self.infos[dep_path]["sample"]
        profile = self.infos[dep_path]["profile"]
        definition = identify_t_decision(dep_path, df, profile)
        self.infos["_t_decision"] = definition
        cand = pd.DataFrame(definition["candidate_columns"]) if definition["candidate_columns"] else \
            pd.DataFrame(columns=["column", "kind_hint", "dtype", "min", "max"])
        cand.to_csv(TABLES_DIR / "t_decision_definition.csv", index=False)
        summary = pd.DataFrame([{
            "dataset": definition["dataset"],
            "deploy_time_column": definition["deploy_time_column"],
            "deploy_slot_column": definition["deploy_slot_column"],
            "t_decision": definition["t_decision_definition"],
        }])
        summary.to_csv(TABLES_DIR / "t_decision_summary.csv", index=False)
        self._log_ok("t_decision Definition",
                     f"dataset={definition['dataset']} time={definition['deploy_time_column']} "
                     f"slot={definition['deploy_slot_column']}")

    def _joins(self) -> None:
        try:
            joins = discover_joins(self.infos)
            joins.to_csv(TABLES_DIR / "join_relationships.csv", index=False)
            self._log_ok("Join Relationships", f"{len(joins)} candidate joins")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Join discovery failed")
            self._log_fail("Join Relationships", f"discovery raised: {exc}")

    def _target_bot(self) -> None:
        matched, summary = bot_identification(self.infos)
        matched.to_csv(TABLES_DIR / "target_wallet_columns.csv", index=False)
        self.infos["_bot_columns"] = matched
        self._log_ok("Target Bot Identification",
                     f"files_with_target={summary['files_with_target']} "
                     f"columns={summary['wallet_columns_found']}")

    def _deployment_analysis(self) -> None:
        dep_path = next((p for p, i in self.infos.items() if i.get("role") == "token_deployments"), None)
        if dep_path is None:
            self._log_fail("Deployment Analysis", "no deployment dataset found")
            return
        df = self.infos[dep_path]["sample"]
        profile = self.infos[dep_path]["profile"]

        mint = pick_col(df, "mint", "token", "mint_address", "token_address", "address")
        deployer = pick_col(df, "deployer", "creator", "authority", "creator_address")
        tdef = self.infos.get("_t_decision", {})
        time_col = tdef.get("deploy_time_column")
        slot_col = tdef.get("deploy_slot_column")
        if mint is None:
            self._log_fail("Deployment Analysis", "no mint/token column detected")
            return
        stats = deployment_stats(df, time_col, slot_col, mint, deployer)
        self.infos["_deployment_stats"] = stats
        pd.DataFrame([{"statistic": k, "value": v} for k, v in stats.items()]).to_csv(
            TABLES_DIR / "deployment_statistics.csv", index=False)
        if time_col and time_col in df.columns:
            deployment_activity_chart(df, time_col, FIGURES_DIR / "deployment_activity.png")
        self._log_ok("Deployment Analysis",
                     f"deployments={stats['total_deployments']} "
                     f"unique_tokens={stats['unique_tokens']}")

    def _bot_buy_matching_and_stats(self) -> None:
        """Load full bot trades, classify buy/sell, match buys to deployments,
        and compute the initial Part-1 statistics (behavioral only)."""
        dep_path = next((p for p, i in self.infos.items() if i.get("role") == "token_deployments"), None)
        if dep_path is None:
            self._log_fail("Bot Buy Matching", "no deployment dataset found")
            return
        dep_sample = self.infos[dep_path]["sample"]
        tdef = self.infos.get("_t_decision", {})
        dep_time = tdef.get("deploy_time_column")
        dep_slot = tdef.get("deploy_slot_column")

        bot_df = resolve_bot_trades(self.infos)
        if bot_df.empty:
            self._log_fail("Bot Buy Matching", "no rows matched the target wallet")
            return
        self.infos["_bot_trades"] = bot_df

        dep_mint = pick_col(dep_sample, "mint", "token", "mint_address", "token_address", "address")
        bot_mint = pick_col(bot_df, "mint", "token", "mint_address", "token_address", "address")
        if dep_mint is None or bot_mint is None:
            self._log_fail("Bot Buy Matching",
                           f"mint column not found (deployments={dep_mint}, bot={bot_mint})")
            return

        bot_time = pick_col(bot_df, "block_time", "timestamp", "time", "ts", "created_at")
        bot_slot = pick_col(bot_df, "slot", "block_slot", "block", "block_number")
        bot_ti = pick_col(bot_df, "tx_index", "transaction_index", "tx_idx", "index_in_block")
        dep_ti = pick_col(dep_sample, "tx_index", "transaction_index", "tx_idx", "index_in_block")

        # --- classify buy vs sell ------------------------------------------
        side_col = pick_col(bot_df, "side", "action", "type", "direction", "kind", "trade_type")
        side_map = {"buy": "buy", "sell": "sell", "b": "buy", "s": "sell",
                    "in": "buy", "out": "sell", "1": "buy", "0": "sell",
                    "swap_in": "buy", "swap_out": "sell", "deposit": "buy",
                    "withdraw": "sell"}
        buys = None
        if side_col is not None:
            norm = bot_df[side_col].astype(str).str.strip().str.lower().map(side_map)
            buys = bot_df[norm == "buy"]
            if buys.empty:
                logger.warning("Side column '%s' present but no 'buy' labels found; "
                               "treating all matched rows as buys.", side_col)
                buys = bot_df
        else:
            amt_col = pick_col(bot_df, "amount", "value", "token_amount", "quantity",
                               "sol_amount", "size", "sol_spent")
            if amt_col is not None and pd.api.types.is_numeric_dtype(bot_df[amt_col]):
                buys = bot_df[pd.to_numeric(bot_df[amt_col], errors="coerce") > 0]
                logger.warning("No side column; classified buys by positive amount ('%s').", amt_col)
            else:
                buys = bot_df
                logger.warning("No side or signed-amount column; cannot split buy/sell - "
                               "treating all target-wallet rows as buys. DOCUMENTED LIMITATION.")
        self.infos["_bot_buys"] = buys

        matched = match_bot_buys(
            buys, dep_sample,
            bot_mint_col=bot_mint, dep_mint_col=dep_mint,
            bot_slot_col=bot_slot, dep_slot_col=dep_slot,
            bot_time_col=bot_time, dep_time_col=dep_time,
            bot_txindex_col=bot_ti, dep_txindex_col=dep_ti,
        )
        matched.to_csv(TABLES_DIR / "bot_buy_deployment_match.csv", index=False)
        self.infos["_bot_match"] = matched

        # --- initial Part-1 statistics --------------------------------------
        rows: list[dict[str, Any]] = []
        rows.append({"statistic": "bot_transactions_total", "value": int(len(bot_df))})
        rows.append({"statistic": "bot_buy_transactions", "value": int(len(buys))})
        rows.append({"statistic": "bot_sell_transactions_inferred", "value": int(len(bot_df) - len(buys))})
        rows.append({"statistic": "unique_tokens_bought", "value": int(len(matched))})
        if bot_time:
            t = coerce_datetime(bot_df[bot_time])
            rows.append({"statistic": "earliest_bot_activity", "value": str(t.min())})
            rows.append({"statistic": "latest_bot_activity", "value": str(t.max())})
        amt_col = pick_col(buys, "amount", "value", "token_amount", "quantity",
                           "sol_amount", "size", "sol_spent", "buy_amount")
        if amt_col:
            a = pd.to_numeric(buys[amt_col], errors="coerce").dropna()
            rows += [
                {"statistic": "entry_size_mean", "value": round(float(a.mean()), 6)},
                {"statistic": "entry_size_median", "value": round(float(a.median()), 6)},
                {"statistic": "entry_size_std", "value": round(float(a.std()), 6)},
                {"statistic": "entry_size_q25", "value": round(float(a.quantile(0.25)), 6)},
                {"statistic": "entry_size_q75", "value": round(float(a.quantile(0.75)), 6)},
            ]
        if "slot_latency" in matched.columns:
            sl = pd.to_numeric(matched["slot_latency"], errors="coerce").dropna()
            zero_share = float((sl == 0).mean()) if len(sl) else float("nan")
            rows.append({"statistic": "zero_block_share", "value": round(zero_share, 4)})
            rows.append({"statistic": "zero_block_entries", "value": int((sl == 0).sum())})
            rows.append({"statistic": "next_slot_entries", "value": int((sl == 1).sum())})
            rows.append({"statistic": "later_entries", "value": int((sl > 1).sum())})
            rows.append({"statistic": "slot_latency_mean", "value": round(float(sl.mean()), 4)})
            rows.append({"statistic": "slot_latency_median", "value": round(float(sl.median()), 4)})
            rows.append({"statistic": "slot_latency_max", "value": int(sl.max()) if len(sl) else ""})
        stats = pd.DataFrame(rows)
        stats.to_csv(TABLES_DIR / "part1_initial_statistics.csv", index=False)
        self.infos["_bot_stats"] = stats
        self._log_ok("Bot Buy Matching & Initial Part-1 Statistics",
                     f"bot txs={len(bot_df)} buys={len(buys)} tokens_matched={len(matched)}")

    def _leakage_audit(self) -> None:
        rows = []
        for path, info in self.infos.items():
            profile = info.get("profile")
            if profile is None:
                continue
            for _, r in profile.iterrows():
                usable, reason, notes = classify_availability(r["column"], r)
                rows.append({
                    "feature_or_column": r["column"],
                    "dataset": path.name,
                    "availability_time": "at_deployment" if usable == "YES"
                    else "pre-deployment (truncated)" if usable == "CONDITIONAL"
                    else "post-deployment only",
                    "usable_for_entry": usable,
                    "reason": reason,
                    "notes": notes,
                })
        audit = pd.DataFrame(rows)
        audit.to_csv(TABLES_DIR / "leakage_audit.csv", index=False)
        n_no = int((audit["usable_for_entry"] == "NO").sum())
        n_cond = int((audit["usable_for_entry"] == "CONDITIONAL").sum())
        self._log_ok("Leakage Audit", f"{n_no} outcome-only, {n_cond} conditional")

    def _report_md(self) -> None:
        lines = [
            "# Data Audit Report", "",
            f"Generated: {datetime.now(timezone.utc).isoformat()}",
            f"Data directory: `{relpath(self.data_dir)}`", "",
            "> This report distinguishes **confirmed from data**, **inferred from structure**, "
            "and **unavailable**. No assumption is presented as fact.", "",
        ]
        lines += self.report

        # Extra findings appended where available.
        bot = self.infos.get("_bot_columns")
        if bot is not None and len(bot):
            lines += ["", "## Target Bot Detail", "", "Rows where the target wallet appears:",
                      "", to_md_table(bot), ""]

        dep = self.infos.get("_deployment_stats")
        if dep:
            lines += ["", "## Deployment Statistics", ""]
            for k, v in dep.items():
                lines.append(f"* **{k}**: {v}")
            lines.append("")

        (REPORTS_DIR / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")
        self._log_ok("Report", "outputs/reports/data_audit.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 - dataset inspection & audit")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="data directory")
    parser.add_argument("--verbose", action="store_true", help="enable DEBUG logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        Audit(args.data).run()
    except FileNotFoundError:
        return 2
    except Exception as exc:  # noqa: BLE001
        logger.error("Audit failed: %s", exc)
        logger.debug("Traceback", exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
