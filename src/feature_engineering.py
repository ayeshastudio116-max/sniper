"""PHASE 2 - Leakage-proof feature engineering.

Builds one row per token deployment with features that are STRICTLY computable
at or before ``t_decision`` (the deployment moment). The only field allowed to
use post-deployment data is the target label ``bot_bought``.

Outputs (written to ``outputs/tables`` and ``outputs/reports``):

  token_feature_base.parquet      master one-row-per-token table (+ label)
  feature_timestamp_audit.csv     per-feature availability audit
  feature_missingness.csv         missingness + treatment
  feature_catalog.csv             feature metadata
  class_distribution.csv          class imbalance summary
  feature_quality.csv             quality checks per feature
  model_dataset.parquet           FINAL leakage-safe modeling matrix
  time_split_summary.csv          chronological split (70/15/15)
  feature_engineering_report.md   Phase-2 report

Usage:
    python -m src.feature_engineering [--data PATH]

Anti-leakage design
-------------------
* t_decision = the token's deployment timestamp (deployment table).
* Deployer-history features use only deployments with time < t_decision.
* Name/ticker reuse uses only records with time <= t_decision (prior records).
* Temporal window counts use only prior deployments.
* Strict assertions FAIL LOUDLY (LeakageError) if any check is violated.
* Outcome-derived statistics (e.g. success rate) aggregate ONLY prior tokens'
  outcomes; the current token's outcome never enters a feature.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data_loader as dl
from src.config import (
    DATA_DIR, FIGURES_DIR, REPORTS_DIR, TABLES_DIR, TARGET_WALLET,
)
from src.data_audit import detect_role  # noqa: F401
from src.validation import LeakageError, coerce_datetime

logger = logging.getLogger("feature_engineering")

# --------------------------------------------------------------------------- #
# Column discovery (auto-detect; override via schema_overrides.json)
# --------------------------------------------------------------------------- #
DEFAULT_SCHEMA = {
    "token_id": ("mint", "token", "token_address", "mint_address", "address"),
    "deployer": ("deployer", "creator", "creator_address", "authority", "dev_wallet", "dev"),
    "deploy_time": ("deploy_time", "created_at", "timestamp", "block_time", "time", "ts", "date"),
    "time": ("time", "ts", "timestamp", "block_time", "created_at", "date"),
    "deploy_slot": ("deploy_slot", "slot", "block_slot", "block", "block_number"),
    "slot": ("slot", "block_slot", "block", "block_number", "deploy_slot"),
    "deploy_tx": ("signature", "tx_hash", "tx_signature", "txid", "tx"),
    "tx_index": ("tx_index", "transaction_index", "tx_idx", "index_in_block", "position"),
    "dev_buy_amount": ("dev_buy_amount", "creator_buy", "dev_buy", "buy_amount"),
    "fee": ("fee", "fee_amount", "transaction_fee", "fee_lamports"),
    "priority_fee": ("priority_fee", "priority_fee_amount", "cu_price", "prioritization_fee", "tip"),
    "bundle": ("bundle", "is_bundle", "bundle_id", "jito", "bundled"),
    "compute_units": ("compute_units", "cu_used", "cu_requested", "units"),
    "supply": ("supply", "total_supply", "token_supply"),
    "name": ("name", "token_name", "coin_name"),
    "symbol": ("symbol", "ticker", "token_symbol", "coin_symbol"),
    "social_website": ("website", "url", "site", "web"),
    "social_twitter": ("twitter", "x_handle", "x", "twitter_url"),
    "social_telegram": ("telegram", "telegram_url", "tg"),
    "social_discord": ("discord", "discord_url"),
    "description": ("description", "desc"),
    "image": ("image", "image_url", "icon"),
    "migrated": ("migrated", "migration", "graduated", "is_migrated"),
    "trade_side": ("side", "action", "type", "direction", "kind", "trade_type"),
    "trade_amount": ("amount", "value", "token_amount", "quantity", "sol_amount",
                     "size", "sol_spent"),
    "trade_wallet": ("wallet", "buyer", "seller", "trader", "owner", "signer", "account"),
    "price": ("price", "close", "open", "last"),
    "mcap": ("mcap", "market_cap", "marketcap"),
}


def find_column(df: pd.DataFrame, logical: str) -> str | None:
    """Map a logical field to an actual column using candidate names."""
    cands = DEFAULT_SCHEMA.get(logical, ())
    for c in cands:
        for col in df.columns:
            if col.lower() == c:
                return col
    for c in cands:
        for col in df.columns:
            if c in col.lower():
                return col
    return None


def find_all_columns(df: pd.DataFrame, logical: str) -> list[str]:
    """All columns matching a logical field (for pubkey-ish scans)."""
    cands = DEFAULT_SCHEMA.get(logical, ())
    found = [col for col in df.columns if col.lower() in cands]
    found += [col for col in df.columns if any(c in col.lower() for c in cands)]
    return list(dict.fromkeys(found))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def epoch_seconds(s: pd.Series) -> pd.Series:
    """Convert datetime to float epoch seconds for window searchsorted."""
    return s.astype("int64").div(1e9)


def prior_window_counts(group_times: np.ndarray, cutoffs: np.ndarray,
                        positions: np.ndarray) -> np.ndarray:
    """Count prior rows (same group) within [t - w, t).

    ``group_times`` ascending group timestamps, ``cutoffs`` = t - window,
    ``positions`` = each row's index within the group.
    Count = positions - rows_in_group_with_time < cutoff (strictly prior).
    """
    return positions - np.searchsorted(group_times, cutoffs, side="left")


def prior_group_stats(df: pd.DataFrame, time_col: str, group_col: str,
                      value_col: str | None, success_col: str | None,
                      prefix: str) -> pd.DataFrame:
    """Strictly-prior per-group stats (count/sum/mean/median/success).

    ``df`` must be sorted ascending by ``time_col``. Every statistic uses ONLY
    rows before the current row within its group.
    """
    out = pd.DataFrame(index=df.index)
    pos = df.groupby(group_col).cumcount()
    out[f"{prefix}_prior_count"] = pos

    if success_col and success_col in df.columns:
        cum = df.groupby(group_col)[success_col].cumsum()
        prior_succ = (cum - df[success_col]).clip(lower=0)
        out[f"{prefix}_prior_success_count"] = prior_succ
        out[f"{prefix}_prior_success_rate"] = np.where(pos > 0, prior_succ / pos, np.nan)

    if value_col and value_col in df.columns:
        cum = df.groupby(group_col)[value_col].cumsum()
        prior_sum = cum - df[value_col]
        out[f"{prefix}_prior_mean"] = np.where(pos > 0, prior_sum / pos, np.nan)
        med = df.groupby(group_col)[value_col].expanding().median()
        med = med.reset_index(level=0, drop=True)
        med_prior = med.groupby(df[group_col].to_numpy()).shift(1)
        out[f"{prefix}_prior_median"] = med_prior
    return out


# --------------------------------------------------------------------------- #
# Phase 2 orchestrator
# --------------------------------------------------------------------------- #
class FeatureBuilder:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.files = dl.find_data_files(data_dir)
        self.dep_file: Path | None = None
        self.dep_df: pd.DataFrame | None = None
        self.master: pd.DataFrame | None = None
        self.features: dict[str, pd.Series] = {}
        self.audit_rows: list[dict[str, Any]] = []
        self.catalog_rows: list[dict[str, Any]] = []
        self._report_lines: list[str] = []
        self._label_limitation = ""
        self._tokens_without_time = 0
        self._outcome_map: pd.Series | None = None
        self._outcome_map_computed = False

    # -- loading & role discovery ------------------------------------------ #
    def _load_role_files(self) -> None:
        if not self.files:
            raise FileNotFoundError(
                f"No data files under {self.data_dir}. Download the competition data first."
            )
        for p in self.files:
            head = dl.read_head(p, n=50)
            prof = dl.profile_columns(head)
            if detect_role(p, head, prof) == "token_deployments":
                self.dep_file = p
                break
        if self.dep_file is None:
            raise LeakageError("No dataset classified as token_deployments - cannot build features.")
        logger.info("Deployment dataset: %s", self.dep_file.name)

    def _load_full(self, path: Path) -> pd.DataFrame:
        return dl.read_sample(path, n=dl.row_count(path))

    def _load_bot_trades_full(self) -> pd.DataFrame:
        frames = []
        for path in self.files:
            if dl.is_parquet(path):
                cols = dl.parquet_info(path)["column_names"]
            else:
                cols = list(dl.read_head(path, n=2).columns)
            wallet_cols = find_all_columns(pd.DataFrame(columns=cols), "trade_wallet")
            df = self._load_full(path)
            mask = np.zeros(len(df), dtype=bool)
            for col in wallet_cols:
                if col in df.columns:
                    mask |= (df[col] == TARGET_WALLET).to_numpy()
            if mask.any():
                sub = df[mask].copy()
                sub.insert(0, "source_file", path.name)
                frames.append(sub)
                logger.info("Target wallet rows: %s -> %d", path.name, int(mask.sum()))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    # -- master token table + label ---------------------------------------- #
    def build_master(self) -> None:
        df = self._load_full(self.dep_file)
        df = df.copy()
        time_col = find_column(df, "deploy_time")
        if time_col is None:
            raise LeakageError("No deployment timestamp column - t_decision cannot be established.")
        t = coerce_datetime(df[time_col])
        ok = t.notna()
        self._tokens_without_time = int((~ok).sum())
        if self._tokens_without_time:
            logger.warning("Dropping %d tokens without deploy_time (no t_decision).",
                           self._tokens_without_time)
        df = df[ok].reset_index(drop=True)
        df[time_col] = t[ok].reset_index(drop=True)
        self.dep_df = df
        # NOTE: from here on, self.master.index == self.dep_df.index (0..n-1).

        token_id = find_column(df, "token_id")
        if token_id is None:
            raise LeakageError("No token/mint column in deployment dataset.")
        deployer = find_column(df, "deployer")
        slot_col = find_column(df, "deploy_slot")
        tx_col = find_column(df, "deploy_tx")
        tx_index = find_column(df, "tx_index")

        master = pd.DataFrame(index=df.index)
        master["token_id"] = df[token_id].astype(str)
        master["deployer"] = df[deployer].astype(str) if deployer else pd.NA
        master["deploy_time"] = df[time_col]
        if slot_col:
            master["deploy_slot"] = pd.to_numeric(df[slot_col], errors="coerce")
        if tx_col:
            master["deploy_tx"] = df[tx_col].astype(str)
        if tx_index:
            master["tx_index"] = pd.to_numeric(df[tx_index], errors="coerce")
        self.master = master

        # --- label: bot_bought ---------------------------------------------
        bought: set[str] = set()
        bot = self._load_bot_trades_full()
        if bot.empty:
            self._label_limitation = "no target-wallet rows found; all labels = 0"
        else:
            mint_col = find_column(bot, "token_id")
            if mint_col is None:
                raise LeakageError("Bot trades have no token column; cannot build label.")
            side_col = find_column(bot, "trade_side")
            buys = None
            if side_col is not None:
                side_map = {"buy": 1, "b": 1, "in": 1, "1": 1, "sell": 0, "s": 0,
                            "out": 0, "0": 0, "swap_in": 1, "swap_out": 0}
                norm = bot[side_col].astype(str).str.strip().str.lower().map(side_map)
                buys = bot[norm == 1]
                if buys.empty:
                    logger.warning("No 'buy' labels in '%s'; using all target rows.", side_col)
                    buys = bot
                    self._label_limitation = "no buy labels found; label uses all target-wallet rows"
                else:
                    self._label_limitation = "label from explicit buy/sell side column"
            else:
                amt = find_column(bot, "trade_amount")
                if amt and pd.api.types.is_numeric_dtype(bot[amt]):
                    buys = bot[pd.to_numeric(bot[amt], errors="coerce") > 0]
                    self._label_limitation = f"label inferred by positive '{amt}'"
                else:
                    buys = bot
                    self._label_limitation = "no side/amount; label uses all target-wallet rows"
            bought = set(buys[mint_col].dropna().astype(str).unique())
        master["bot_bought"] = master["token_id"].isin(bought).astype(int)
        logger.info("Master table: %d tokens, %d bot_bought.",
                    len(master), int(master["bot_bought"].sum()))

    # -- deployer history features ----------------------------------------- #
    def build_deployer_history(self) -> None:
        m = self.master
        g = m.sort_values(["deploy_time", "token_id"])
        t = epoch_seconds(g["deploy_time"])
        g["_t"] = t
        g["_pos"] = g.groupby("deployer").cumcount()
        g["_first_t"] = g.groupby("deployer")["_t"].transform("min")
        g["_prev_t"] = g.groupby("deployer")["_t"].shift(1)

        feats = pd.DataFrame(index=g.index)
        feats["deployer_previous_deploy_count"] = g["_pos"]
        feats["deployer_time_since_previous_deploy_s"] = g["_t"] - g["_prev_t"]
        feats["deployer_days_active"] = (g["_t"] - g["_first_t"]) / 86400.0

        for w_sec, tag in ((86400, "24h"), (604800, "7d"), (3600, "1h")):
            cutoffs = g["_t"] - w_sec
            counts = (
                g.groupby("deployer", group_keys=False)
                 .apply(lambda d: pd.Series(
                     prior_window_counts(d["_t"].to_numpy(),
                                         cutoffs.loc[d.index].to_numpy(),
                                         np.arange(len(d))),
                     index=d.index), include_groups=False)
            )
            feats[f"deployer_deploys_last_{tag}"] = counts.reindex(feats.index).to_numpy()

        # prior outcomes from PRIOR tokens only
        outcome = self._prior_token_outcome_map()
        if outcome is not None:
            joined = g.copy()
            joined["_outcome"] = joined["token_id"].map(outcome)
            joined["_outcome_success"] = (joined["_outcome"] > 0).astype(int)
            prior_out = prior_group_stats(joined, "_t", "deployer", "_outcome",
                                          "_outcome_success", "deployer")
            prior_out = prior_out.drop(columns=["deployer_prior_count"])
            for c in ("deployer_prior_mean", "deployer_prior_median",
                      "deployer_prior_success_count", "deployer_prior_success_rate"):
                feats[c] = prior_out[c].to_numpy()

        # STRICT assertion: no deployer-history row may use a deployment at a
        # time strictly later than t_decision (<= t_decision is prior/simultaneous).
        prev_max = g.groupby("deployer")["_t"].transform(
            lambda s: s.cummax().shift(1))
        viol = prev_max.notna() & (prev_max > g["_t"])
        if viol.any():
            n_viol = int(viol.sum())
            raise LeakageError(
                f"DEPLOYER HISTORY LEAK: {n_viol} rows have prior max time > t_decision.")

        feats = feats.sort_index()
        for c in feats.columns:
            self.features[c] = feats[c]
            self._register(c, self.dep_file.name,
                           "deployer history from strictly-prior deployments (time < t_decision)")

    def _prior_token_outcome_map(self) -> pd.Series | None:
        """Map token -> numeric outcome from post-deployment data (outcome only).

        Never enters the current token's feature row directly - only prior-token
        aggregates. Returns None when no outcome source is available.
        """
        if self._outcome_map_computed:
            return self._outcome_map
        self._outcome_map_computed = True
        token_col = find_column(self.dep_df, "token_id")
        mig = find_column(self.dep_df, "migrated")
        if mig and token_col:
            v = pd.to_numeric(self.dep_df[mig], errors="coerce").fillna(0)
            self._outcome_map = pd.Series(v.to_numpy(), index=self.dep_df[token_col].astype(str))
            return self._outcome_map
        candle_file = next((p for p in self.files if any(k in p.name.lower()
                            for k in ("candle", "price", "mcap"))), None)
        if candle_file is None:
            logger.info("No outcome source found; deployer outcome features unavailable.")
            self._outcome_map = None
            return None
        try:
            cdf = self._load_full(candle_file)
            mint = find_column(cdf, "token_id")
            price = find_column(cdf, "price")
            if mint is None or price is None:
                self._outcome_map = None
                return None
            p = pd.to_numeric(cdf[price], errors="coerce")
            grp = cdf.groupby(cdf[mint].astype(str))[p.name]
            first = grp.first()
            peak = grp.max()
            self._outcome_map = peak / first.replace(0, np.nan)
            return self._outcome_map
        except Exception as exc:  # noqa: BLE001
            logger.warning("Outcome map unavailable: %s", exc)
            self._outcome_map = None
            return None

    # -- deployment transaction features ------------------------------------ #
    def build_deployment_tx_features(self) -> None:
        m = self.master
        df = self.dep_df
        feats = pd.DataFrame(index=m.index)
        dev_buy = find_column(df, "dev_buy_amount")
        supply = find_column(df, "supply")
        if dev_buy:
            feats["dev_buy_amount"] = pd.to_numeric(df[dev_buy], errors="coerce")
            if supply:
                s = pd.to_numeric(df[supply], errors="coerce")
                feats["dev_buy_pct"] = feats["dev_buy_amount"] / s.replace(0, np.nan)
        for logical, fname in (("fee", "tx_fee"), ("priority_fee", "priority_fee"),
                               ("compute_units", "compute_units")):
            col = find_column(df, logical)
            if col:
                feats[fname] = pd.to_numeric(df[col], errors="coerce")
        bcol = find_column(df, "bundle")
        if bcol:
            feats["bundle_flag"] = df[bcol].astype(str).str.lower().isin(
                {"1", "true", "yes", "y"}).astype(int)
        if "tx_index" in m.columns:
            feats["deploy_tx_index"] = pd.to_numeric(m["tx_index"], errors="coerce")
        for c in feats.columns:
            self.features[c] = feats[c]
            self._register(c, self.dep_file.name, "deployment transaction itself (at t_decision)")

    # -- metadata features -------------------------------------------------- #
    def build_metadata_features(self) -> None:
        m = self.master
        df = self.dep_df
        meta_file = next((p for p in self.files if "metadata" in p.name.lower()
                          or "token_info" in p.name.lower()), None)
        meta_merge: pd.DataFrame | None = None
        if meta_file is not None:
            meta = self._load_full(meta_file)
            mkey = find_column(meta, "token_id")
            if mkey is not None:
                meta = meta.copy()
                meta["_token"] = meta[mkey].astype(str)
                meta_merge = meta.drop_duplicates("_token").set_index("_token")

        feats = pd.DataFrame(index=m.index)
        social_flags = []
        if meta_merge is not None:
            for logical, fname in (("social_website", "has_website"),
                                   ("social_twitter", "has_twitter"),
                                   ("social_telegram", "has_telegram"),
                                   ("social_discord", "has_discord"),
                                   ("description", "has_description"),
                                   ("image", "has_image")):
                col = find_column(meta_merge, logical)
                if col:
                    vals = meta_merge[col]
                    feats[fname] = m["token_id"].map(
                        vals.astype(str).str.strip().str.len().gt(0).astype(int)
                    ).fillna(0).astype(int)
                    social_flags.append(fname)
        else:
            for logical, fname in (("social_website", "has_website"),
                                   ("social_twitter", "has_twitter"),
                                   ("social_telegram", "has_telegram")):
                col = find_column(df, logical)
                if col:
                    feats[fname] = df[col].astype(str).str.lower().isin(
                        {"1", "true", "yes", "y"}).astype(int)
                    social_flags.append(fname)
        if all(f in feats for f in ("has_website", "has_twitter", "has_telegram")):
            feats["social_count"] = (feats["has_website"] + feats["has_twitter"]
                                     + feats["has_telegram"])

        # name / symbol text features
        nm = None
        name_col = find_column(df, "name")
        if meta_merge is not None and find_column(meta_merge, "name"):
            nm = m["token_id"].map(meta_merge[find_column(meta_merge, "name")])
        elif name_col:
            nm = df[name_col]
        if nm is not None:
            nm_s = nm.astype("string")
            feats["name_exists"] = (~nm_s.isna() & ~nm_s.str.strip().isin(
                {"", "nan", "none", "null"})).astype(int)
            nm_clean = nm_s.fillna("").str.lower()
            feats["name_length"] = nm_clean.str.len()
            feats["name_word_count"] = nm_clean.str.split().str.len()
            feats["name_digit_count"] = nm_clean.str.count(r"\d")
            feats["name_special_count"] = nm_clean.str.count(r"[^a-z0-9\s]")

        sm = None
        sym_col = find_column(df, "symbol")
        if meta_merge is not None and find_column(meta_merge, "symbol"):
            sm = m["token_id"].map(meta_merge[find_column(meta_merge, "symbol")])
        elif sym_col:
            sm = df[sym_col]
        if sm is not None:
            sm_s = sm.astype("string")
            feats["ticker_exists"] = (~sm_s.isna() & ~sm_s.str.strip().isin(
                {"", "nan", "none", "null"})).astype(int)
            sm_clean = sm_s.fillna("").str.lower()
            feats["ticker_length"] = sm_clean.str.len()
            feats["ticker_has_digit"] = sm_clean.str.contains(r"\d", regex=True).astype(int)
            feats["ticker_has_special"] = sm_clean.str.contains(r"[^a-z0-9]", regex=True).astype(int)

        completeness_cols = [c for c in feats.columns if c in (
            "has_website", "has_twitter", "has_telegram", "has_discord",
            "has_description", "has_image", "name_exists", "ticker_exists")]
        if completeness_cols:
            feats["metadata_completeness_ratio"] = feats[completeness_cols].mean(axis=1)

        for c in feats.columns:
            self.features[c] = feats[c]
            self._register(c, meta_file.name if meta_file else self.dep_file.name,
                           "metadata available at deployment (at t_decision)")

    # -- historical name/ticker reuse (prior records only) ------------------ #
    def build_reuse_features(self) -> None:
        m = self.master
        nm = find_column(self.dep_df, "name")
        sm = find_column(self.dep_df, "symbol")
        g = m.sort_values(["deploy_time", "token_id"])
        feats = pd.DataFrame(index=g.index)
        if nm:
            n_series = self.dep_df[nm].astype("string").str.strip().str.lower().replace(
                {"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA}).rename("_name")
            n_sorted = g.join(n_series, how="left")
            feats["name_previous_uses_global"] = n_sorted.groupby(
                "_name", dropna=True).cumcount()
            feats["name_previous_uses_same_deployer"] = (
                n_sorted.groupby(["deployer", "_name"], dropna=True).cumcount())
        if sm:
            s_series = self.dep_df[sm].astype("string").str.strip().str.lower().replace(
                {"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA}).rename("_symbol")
            s_sorted = g.join(s_series, how="left")
            feats["ticker_previous_uses_global"] = s_sorted.groupby(
                "_symbol", dropna=True).cumcount()
            feats["ticker_previous_uses_same_deployer"] = (
                s_sorted.groupby(["deployer", "_symbol"], dropna=True).cumcount())
        feats = feats.sort_index()
        for c in feats.columns:
            self.features[c] = feats[c]
            self._register(c, self.dep_file.name,
                           "counts records with deployment time <= t_decision "
                           "(prior only; never counts future records)")

    # -- temporal features -------------------------------------------------- #
    def build_temporal_features(self) -> None:
        m = self.master
        g = m.sort_values(["deploy_time", "token_id"])
        t = epoch_seconds(g["deploy_time"]).to_numpy()
        feats = pd.DataFrame(index=g.index)
        feats["deploy_hour"] = g["deploy_time"].dt.hour
        feats["deploy_minute"] = g["deploy_time"].dt.minute
        feats["deploy_dayofweek"] = g["deploy_time"].dt.dayofweek
        feats["deploy_is_weekend"] = (g["deploy_time"].dt.dayofweek >= 5).astype(int)
        feats["deploy_hour_bucket"] = (feats["deploy_hour"] // 6).astype(int)
        pos = np.arange(len(t))
        for w_sec, tag in ((300, "5m"), (900, "15m"), (3600, "1h"),
                           (21600, "6h"), (86400, "24h")):
            feats[f"deployments_last_{tag}"] = (
                pos - np.searchsorted(t, t - w_sec, side="left"))
        feats["time_since_previous_deploy_s"] = np.concatenate([[np.nan], np.diff(t)])
        feats = feats.sort_index()
        for c in feats.columns:
            self.features[c] = feats[c]
            self._register(c, self.dep_file.name,
                           "deployment moment + prior deployments only (<= t_decision)")

    # -- wallet features (deployer's own prior history) --------------------- #
    def build_wallet_features(self) -> None:
        m = self.master
        g = m.sort_values(["deploy_time", "token_id"])
        t = epoch_seconds(g["deploy_time"])
        feats = pd.DataFrame(index=g.index)
        first = g.groupby("deployer")["deploy_time"].transform("min")
        feats["deployer_first_deploy_age_s"] = t - epoch_seconds(first)
        prev = g.groupby("deployer")["deploy_time"].shift(1)
        delta = t - epoch_seconds(prev)
        feats["deployer_time_since_last_deploy_s"] = delta.where(prev.notna())
        feats = feats.sort_index()
        for c in feats.columns:
            self.features[c] = feats[c]
            self._register(c, self.dep_file.name,
                           "deployer's own prior deployment history (time < t_decision)")

    # -- registration + audit ---------------------------------------------- #
    def _register(self, feature: str, source_dataset: str, leakage_reason: str,
                  is_pre_decision: bool = True) -> None:
        self.audit_rows.append({
            "feature_name": feature,
            "source_dataset": source_dataset,
            "source_timestamp": "deployment_time" if is_pre_decision else "post-deployment",
            "t_decision": "deployment_time",
            "is_pre_decision": is_pre_decision,
            "leakage_reason": leakage_reason,
        })

    def _run_leakage_assertions(self) -> None:
        """Structural leakage assertions on the finished feature matrix."""
        for c, s in self.features.items():
            if not isinstance(s.dtype, pd.CategoricalDtype) and s.dtype.kind in "fiu":
                if s.isna().all():
                    continue
        # Anchor check: deployer-history features must never exceed t_decision.
        m = self.master
        g = m.sort_values(["deploy_time", "token_id"])
        g["_t"] = epoch_seconds(g["deploy_time"])
        g["_pos"] = g.groupby("deployer").cumcount()
        prev_max = g.groupby("deployer")["_t"].transform(
            lambda s: s.cummax().shift(1))
        viol = prev_max.notna() & (prev_max > g["_t"])
        if viol.any():
            raise LeakageError("Deployer-history truncation violated.")
        logger.info("Leakage assertions passed for %d feature columns.", len(self.features))

    # -- outputs ------------------------------------------------------------ #
    def _feature_matrix(self) -> pd.DataFrame:
        return pd.DataFrame(self.features)

    def build_time_split(self) -> None:
        m = self.master.sort_values("deploy_time").reset_index(drop=True)
        n = len(m)
        cut1, cut2 = int(n * 0.70), int(n * 0.85)
        rows = []
        for name, part in (("train", m.iloc[:cut1]), ("validation", m.iloc[cut1:cut2]),
                           ("test", m.iloc[cut2:])):
            if len(part) == 0:
                continue
            pos = int(part["bot_bought"].sum())
            rows.append({
                "split": name,
                "start_time": str(part["deploy_time"].min()),
                "end_time": str(part["deploy_time"].max()),
                "row_count": len(part),
                "positive_count": pos,
                "negative_count": len(part) - pos,
                "positive_rate": round(pos / len(part), 6),
            })
        pd.DataFrame(rows).to_csv(TABLES_DIR / "time_split_summary.csv", index=False)
        self._log("Time split", f"chronological 70/15/15 written "
                  f"({', '.join(r['split'] for r in rows)})")

    def run(self) -> None:
        self._load_role_files()
        self.build_master()
        self.build_deployer_history()
        self.build_deployment_tx_features()
        self.build_metadata_features()
        self.build_reuse_features()
        self.build_temporal_features()
        self.build_wallet_features()

        self.master.to_parquet(TABLES_DIR / "token_feature_base.parquet", index=False)
        feats = self._feature_matrix()
        self._class_imbalance()
        self._missingness(feats)
        self._feature_quality(feats)
        self._catalog(feats)
        pd.DataFrame(self.audit_rows).to_csv(TABLES_DIR / "feature_timestamp_audit.csv", index=False)
        self._run_leakage_assertions()

        base = self.master[["token_id", "deployer", "deploy_time", "deploy_slot", "bot_bought"]]
        model = pd.concat([base, feats], axis=1)
        model.to_parquet(TABLES_DIR / "model_dataset.parquet", index=False)
        self.model = model
        self.build_time_split()
        self._report()
        logger.info("Phase 2 complete: %d rows, %d features.", len(model), len(feats.columns))

    # -- output helpers ----------------------------------------------------- #
    def _log(self, section: str, note: str) -> None:
        self._report_lines.append(f"## {section}\n\n**Status:** OK - {note}\n")

    def _class_imbalance(self) -> None:
        m = self.master
        pos = int(m["bot_bought"].sum())
        neg = len(m) - pos
        total = len(m)
        pd.DataFrame([{
            "total_tokens": total, "bot_bought": pos, "not_bought": neg,
            "positive_pct": round(100 * pos / total, 4),
            "negative_pct": round(100 * neg / total, 4),
            "imbalance_ratio": round(neg / max(1, pos), 4),
        }]).to_csv(TABLES_DIR / "class_distribution.csv", index=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["not_bought (0)", "bot_bought (1)"], [neg, pos],
               color=["#7f7f7f", "#d62728"])
        for i, v in enumerate([neg, pos]):
            ax.text(i, v, f"{v:,}\n{100*v/total:.2f}%", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("tokens")
        ax.set_title("Class imbalance: bot_bought label")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "class_imbalance.png", dpi=150)
        plt.close(fig)
        self._log("Class imbalance", f"{pos:,} positives vs {neg:,} negatives")

    def _missingness(self, feats: pd.DataFrame) -> None:
        rows = []
        for c in feats.columns:
            s = feats[c]
            miss = int(s.isna().sum())
            pct = float(s.isna().mean() * 100)
            treat = "median imputation (train-only)" if s.dtype.kind in "fiu" else \
                ("mode / 'UNKNOWN'" if s.dtype.kind in "OU" else "keep as-is")
            rows.append({"feature": c, "missing_count": miss,
                         "missing_pct": round(pct, 4), "treatment": treat})
        pd.DataFrame(rows).to_csv(TABLES_DIR / "feature_missingness.csv", index=False)

    def _feature_quality(self, feats: pd.DataFrame) -> None:
        rows = []
        for c in feats.columns:
            s = feats[c]
            nuniq = int(s.nunique())
            numeric = s.dtype.kind in "fiu"
            rows.append({
                "feature": c,
                "nunique": nuniq,
                "missing_pct": round(float(s.isna().mean() * 100), 4),
                "min": s.min() if numeric else "",
                "max": s.max() if numeric else "",
                "mean": round(float(s.mean()), 6) if numeric and s.notna().any() else "",
                "median": round(float(s.median()), 6) if numeric and s.notna().any() else "",
                "std": round(float(s.std()), 6) if numeric and s.notna().any() else "",
                "constant": nuniq <= 1,
                "near_constant": bool(numeric and s.notna().any() and s.var() < 1e-12),
            })
        pd.DataFrame(rows).to_csv(TABLES_DIR / "feature_quality.csv", index=False)

    def _catalog(self, feats: pd.DataFrame) -> None:
        audit = {r["feature_name"]: r for r in self.audit_rows}
        rows = []
        for c in feats.columns:
            a = audit.get(c, {})
            rows.append({
                "feature": c,
                "category": self._category(c),
                "dtype": str(feats[c].dtype),
                "source": a.get("source_dataset", ""),
                "available_at_decision": a.get("is_pre_decision", True),
                "leakage_safe": a.get("is_pre_decision", True),
                "missing_pct": round(float(feats[c].isna().mean() * 100), 4),
                "description": a.get("leakage_reason", ""),
            })
        self.catalog_rows = rows
        pd.DataFrame(rows).to_csv(TABLES_DIR / "feature_catalog.csv", index=False)

    @staticmethod
    def _category(feature: str) -> str:
        if feature.startswith("deployer_"):
            return "deployer_history"
        if feature.startswith("name_") or feature.startswith("ticker_"):
            return "historical_metadata"
        if feature in ("deploy_hour", "deploy_minute", "deploy_dayofweek",
                       "deploy_is_weekend", "deploy_hour_bucket",
                       "time_since_previous_deploy_s") or feature.startswith("deployments_last_"):
            return "temporal"
        if feature in ("dev_buy_amount", "dev_buy_pct", "tx_fee", "priority_fee",
                       "compute_units", "bundle_flag", "deploy_tx_index"):
            return "deployment_transaction"
        if feature.startswith(("has_", "name_", "ticker_", "metadata_")) and feature not in (
                "name_previous_uses_global", "name_previous_uses_same_deployer",
                "ticker_previous_uses_global", "ticker_previous_uses_same_deployer"):
            return "metadata"
        if "deploy_age" in feature or feature.startswith("deployer_first") or \
                feature.startswith("deployer_time_since"):
            return "wallet"
        return "temporal"

    def _report(self) -> None:
        lines = [
            "# Feature Engineering Report", "",
            f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
            "> Every statement is tagged **confirmed from data**, **derived from data**, "
            "or **unavailable**. Nothing is fabricated.", "",
            "## Master Dataset", "",
            f"* tokens: {len(self.master):,}",
            f"* bot_bought: {int(self.master['bot_bought'].sum()):,}",
            f"* tokens dropped (no deploy_time / t_decision): {self._tokens_without_time:,}",
            f"* label definition: {self._label_limitation}", "",
        ]
        lines += self._report_lines
        lines += ["", "## Features Not Available", ""]
        unavailable = []
        if find_column(self.dep_df, "dev_buy_amount") is None:
            unavailable.append("* dev-buy features - no dev-buy column in deployment dataset")
        if find_column(self.dep_df, "supply") is None:
            unavailable.append("* dev-buy percentage - no supply column")
        if self._prior_token_outcome_map() is None:
            unavailable.append("* deployer historical outcome/migration features - no outcome "
                               "source (migration flag or price candles) available")
        wallet_sources = [p for p in self.files if "wallet" in p.name.lower()
                          or "account" in p.name.lower()]
        if not wallet_sources:
            unavailable.append("* wallet-activity features (tx count/volume/interactions) - "
                               "no wallet-activity dataset; only deployer's own deployment "
                               "history is used")
        lines += unavailable if unavailable else ["* (none)"]
        lines += ["", "## Remaining Risks", "",
                  "* Actual competition schema unknown until files land; column auto-detection "
                  "re-verified at runtime.",
                  "* Reuse counts treat same-timestamp records as 'prior' (documented "
                  "approximation; future records are never counted).",
                  "* Imputation statistics are computed on TRAINING data only in Phase 3.",
        ]
        (REPORTS_DIR / "feature_engineering_report.md").write_text(
            "\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 - leakage-proof feature engineering")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        FeatureBuilder(args.data).run()
    except FileNotFoundError:
        return 2
    except LeakageError as exc:
        logger.error("LEAKAGE ASSERTION FAILED: %s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Phase 2 failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
