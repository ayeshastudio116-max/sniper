"""Anti-leakage tests — the enforcement layer for the t_decision rule.

These tests encode the competition's disqualifying condition:

    * every feature timestamp <= t_decision
    * deployer-history records must precede the current deployment
    * no current-token outcome in features
    * no post-deployment trades in features
    * no future wallet activity / metadata / price / mcap data

When the real feature table exists, the same helpers run against it in the
pipeline (see feature_engineering + the notebook leakage audit). These unit
tests verify the helpers themselves are strict.
"""
import pandas as pd
import pytest

from src.data_audit import classify_availability
from src.validation import (
    FeatureTimeGuard,
    LeakageError,
    assert_all_before_or_at,
    filter_before_or_at,
    verify_deployer_history_truncation,
)


# --- Rule 1: feature availability time <= t_decision -------------------------
def test_no_future_feature_rows():
    features = pd.DataFrame({"token": ["t1", "t2"], "feature_time": [100, 300]})
    # t_decision per token = 200
    with pytest.raises(LeakageError):
        assert_all_before_or_at(features["feature_time"], 200, "feature_time")


def test_no_future_feature_rows_clean():
    features = pd.DataFrame({"token": ["t1", "t2"], "feature_time": [100, 200]})
    assert_all_before_or_at(features["feature_time"], 200, "feature_time")  # no raise


# --- Rule 2: deployer history truncated at t_decision ------------------------
def test_deployer_history_truncated():
    history = pd.DataFrame({
        "deployer": ["D1", "D1"],
        "ts": pd.to_datetime(["2025-01-01", "2025-01-03"]),
    })
    deploys = pd.DataFrame({
        "deployer": ["D1"],
        "deploy_time": pd.to_datetime(["2025-01-02"]),
    })
    offenders = verify_deployer_history_truncation(
        history, "deployer", "ts", deploys, "deploy_time")
    assert len(offenders) == 1


# --- Rule 3: outcome columns rejected as features ----------------------------
@pytest.mark.parametrize("col", [
    "price_1h", "mcap_after", "market_cap", "migrated", "outcome",
    "pnl_30min", "return_pct", "volume_1h",
])
def test_outcome_columns_rejected_as_features(col):
    usable, _, _ = classify_availability(col, pd.Series(dtype=object))
    assert usable == "NO"


@pytest.mark.parametrize("col", [
    "mint", "token_name", "symbol", "dev_buy_amount", "priority_fee",
    "bundle_tip", "deployer", "slot", "timestamp",
])
def test_deployment_time_fields_allowed(col):
    usable, _, _ = classify_availability(col, pd.Series(dtype=object))
    assert usable in {"YES", "CONDITIONAL"}


# --- Rule 4: post-deployment trades banned from features ---------------------
def test_post_deployment_trade_column_rejected():
    usable, reason, _ = classify_availability("post_deploy_trade_count",
                                              pd.Series(dtype=object))
    assert usable == "NO"
    assert "post-deployment" in reason.lower()


# --- Rule 5: FeatureTimeGuard refuses unusable columns -----------------------
def test_feature_time_guard_rejects_unusable_column():
    guard = FeatureTimeGuard()
    guard.register("future_price", "candles", available_at=999, usable=False,
                   reason="post-deployment data", is_outcome=False)
    with pytest.raises(LeakageError):
        guard.assert_clean_feature_columns(pd.DataFrame(), pd.Series(dtype=float))


def test_feature_time_guard_allows_outcome_label_as_target():
    guard = FeatureTimeGuard()
    guard.register("bot_bought", "labels", available_at=999, usable=False,
                   reason="outcome label", is_outcome=True)
    guard.assert_clean_feature_columns(pd.DataFrame(), pd.Series(dtype=float))  # no raise


# --- Rule 6: truncation helper drops future rows -----------------------------
def test_truncation_drops_future_rows():
    df = pd.DataFrame({"slot": [10, 20, 30, 40]})
    truncated = filter_before_or_at(df, "slot", 30)
    assert truncated["slot"].max() <= 30
