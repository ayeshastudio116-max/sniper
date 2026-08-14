"""Phase 1 data-quality tests run against the actual datasets in ``data/``.

These verify the ground assumptions the whole pipeline depends on:
required datasets/columns exist, timestamps/slots/tokens are valid, the target
wallet is identifiable, duplicate/missing/impossible-value checks pass, and the
deployment <-> bot-buy relationship is consistent.

When the real competition files replace the fixture, the same tests re-validate
them. If ``data/`` is empty the tests are skipped (never guessed).
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA_DIR, TARGET_WALLET
from src.data_loader import find_data_files, parquet_info, read_head, row_count
from src.feature_engineering import find_column
from src.validation import coerce_datetime, duplicate_count, is_unique_key, missing_pct

FILES = {p.name for p in find_data_files(DATA_DIR)}

pytestmark = pytest.mark.skipif(
    not FILES, reason="no data files in data/ - download competition data first")


def _read(name_part: str) -> pd.DataFrame:
    path = next((p for p in find_data_files(DATA_DIR)
                 if name_part.lower() in p.name.lower()), None)
    if path is None:
        raise FileNotFoundError(name_part)
    return pd.read_parquet(path)


# --- dataset presence -------------------------------------------------------- #
def test_required_datasets_present():
    names = " ".join(FILES).lower()
    for key in ("deploy", "trade", "candle", "metadata"):
        assert key in names, f"missing dataset with '{key}' in filename: {sorted(FILES)}"


def test_datasets_nonempty():
    for p in find_data_files(DATA_DIR):
        assert row_count(p) > 0, f"{p.name} is empty"


# --- required columns -------------------------------------------------------- #
def test_deployments_required_columns():
    df = _read("deploy")
    for logical in ("token_id", "deployer", "deploy_time", "deploy_slot"):
        assert find_column(df, logical) is not None, f"{logical} missing in deployments"


def test_bot_trades_required_columns():
    df = _read("trade")
    for logical in ("token_id", "trade_wallet", "trade_side", "trade_amount"):
        assert find_column(df, logical) is not None, f"{logical} missing in bot trades"


def test_candles_required_columns():
    df = _read("candle")
    for logical in ("token_id", "time", "price"):
        assert find_column(df, logical) is not None, f"{logical} missing in candles"


# --- target wallet ----------------------------------------------------------- #
def test_target_wallet_identified_in_trades():
    df = _read("trade")
    wallet = find_column(df, "trade_wallet")
    assert wallet is not None
    assert (df[wallet].astype(str) == TARGET_WALLET).any(), \
        f"target wallet {TARGET_WALLET} not found in trades"


# --- timestamps / slots valid ------------------------------------------------ #
def test_timestamps_in_plausible_range():
    for name in ("deploy", "trade"):
        df = _read(name)
        col = find_column(df, "deploy_time" if name == "deploy" else "time")
        t = coerce_datetime(df[col]).dropna()
        assert (t.dt.year.between(2020, 2035)).all(), f"{name} has impossible timestamps"
        assert len(t) == len(df), f"{name} has null timestamps"


def test_deploy_slots_valid():
    df = _read("deploy")
    slot = find_column(df, "deploy_slot")
    s = pd.to_numeric(df[slot], errors="coerce").dropna()
    assert (s >= 0).all(), "negative deploy slots"
    assert len(s) / len(df) > 0.95, "too many null/invalid deploy slots"


# --- identifiers valid ------------------------------------------------------- #
def test_token_identifiers_unique_per_dataset():
    dep = _read("deploy")
    mint = find_column(dep, "token_id")
    assert is_unique_key(dep, mint), "deployment dataset has duplicate token ids"


# --- duplicate / missing checks ---------------------------------------------- #
def test_no_full_row_duplicates_in_deployments():
    dep = _read("deploy")
    assert duplicate_count(dep) == 0, "deployments contain duplicated rows"


def test_missingness_within_budget():
    dep = _read("deploy")
    for col in dep.columns:
        pct = missing_pct(dep[col])
        assert pct < 100.0, f"column '{col}' is entirely missing"


# --- deployment <-> bot-buy relationship ------------------------------------- #
def test_bot_buys_link_to_deployments():
    dep = _read("deploy")
    trades = _read("trade")
    mint_dep = find_column(dep, "token_id")
    mint_tr = find_column(trades, "token_id")
    side = find_column(trades, "trade_side")
    wallet = find_column(trades, "trade_wallet")
    dep_mints = set(dep[mint_dep].astype(str))
    bot = trades.loc[trades[wallet].astype(str) == TARGET_WALLET]
    if side is not None:
        bot = bot.loc[bot[side].astype(str).str.lower().isin({"buy", "b", "in", "1"})]
    bought = set(bot[mint_tr].astype(str))
    assert bought <= dep_mints, \
        f"{len(bought - dep_mints)} bought tokens have no deployment record"


def test_deployment_buy_time_ordering():
    """Bot buys must not precede their token's deployment (t_decision)."""
    dep = _read("deploy")
    trades = _read("trade")
    dep_t_col = find_column(dep, "deploy_time")
    dep_t = coerce_datetime(dep[dep_t_col])
    mint_dep = find_column(dep, "token_id")
    dep_map = dict(zip(dep[mint_dep].astype(str), dep_t))
    mint_tr = find_column(trades, "token_id")
    tr_t_col = find_column(trades, "time")
    tr_t = coerce_datetime(trades[tr_t_col])
    wallet = find_column(trades, "trade_wallet")
    bot = trades.loc[trades[wallet].astype(str) == TARGET_WALLET]
    bad = 0
    for i, r in bot.iterrows():
        dep_ts = dep_map.get(str(r[mint_tr]))
        buy_ts = tr_t.loc[i]
        if dep_ts is not None and not pd.isna(buy_ts) and buy_ts < dep_ts:
            bad += 1
    assert bad == 0, f"{bad} bot buys strictly precede their deployment"
