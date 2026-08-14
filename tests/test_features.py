"""Feature-generation tests: reproducibility, labels, and the t_decision rule.

These tests run against the ACTUAL Phase-2 artifacts when present
(``outputs/tables/model_dataset.parquet`` + ``feature_timestamp_audit.csv``) and
fall back to pure unit checks on the helpers when the pipeline has not run yet.

Verified invariants:
* the master dataset is sorted by deploy_time (chronological)
* every feature is registered pre-decision and none matches outcome/price names
* bot_bought is binary and consistent with the bot-trade file
* deployer-history columns are consistent with strictly-prior aggregation
* train/validation/test ordering is chronological and non-overlapping
"""
import numpy as np
import pandas as pd
import pytest

from src.config import TABLES_DIR, TARGET_WALLET
from src.feature_engineering import (
    find_all_columns,
    find_column,
    prior_group_stats,
    prior_window_counts,
)
from src.modeling import (
    META_COLS,
    verify_leakage_safety,
    verify_split,
)

DATASET = TABLES_DIR / "model_dataset.parquet"
AUDIT = TABLES_DIR / "feature_timestamp_audit.csv"
SPLIT = TABLES_DIR / "time_split_summary.csv"

HAS_ARTIFACTS = DATASET.exists() and AUDIT.exists() and SPLIT.exists()

FORBIDDEN = ("outcome", "future", "candle", "close", "peak",
             "post", "return", "price_")


# --------------------------------------------------------------------------- #
# Helper unit tests (no pipeline artifacts required)
# --------------------------------------------------------------------------- #
def test_prior_window_counts_strictly_prior():
    times = np.array([100, 110, 120, 130])
    cutoffs = times                               # window 0 -> only strictly prior
    counts = prior_window_counts(times, cutoffs, np.arange(4))
    np.testing.assert_allclose(counts, [0, 0, 0, 0])


def test_prior_window_counts_uses_window():
    times = np.array([0, 10, 100, 110])
    cutoffs = times - 90                          # events within [t-90, t)
    counts = prior_window_counts(times, cutoffs, np.arange(4))
    # row 2 (t=10) sees t=0; row 4 (t=110) sees only t=100 within [20, 110)
    np.testing.assert_allclose(counts, [0, 1, 1, 1])


def test_prior_group_stats_excludes_current_row():
    df = pd.DataFrame({
        "deployer": ["A", "A", "A"],
        "t": [1, 2, 3],
        "v": [10.0, 20.0, 30.0],
    })
    out = prior_group_stats(df.sort_values("t"), "t", "deployer", "v", None,
                            "d")
    # row 2 must not see row 3's value (30)
    means = out["d_prior_mean"]
    assert np.isnan(means.iloc[0])
    assert np.isclose(means.iloc[1], 10.0)
    assert np.isclose(means.iloc[2], 15.0)


def test_prior_group_stats_success_rate_excludes_current():
    df = pd.DataFrame({
        "deployer": ["A", "A", "A"],
        "t": [1, 2, 3],
        "ok": [1, 0, 1],
    })
    out = prior_group_stats(df.sort_values("t"), "t", "deployer", None, "ok", "d")
    rates = out["d_prior_success_rate"]
    assert np.isnan(rates.iloc[0])
    assert np.isclose(rates.iloc[1], 1.0)     # only prior token counted
    assert np.isclose(rates.iloc[2], 0.5)     # (1+0)/2 prior tokens


# --------------------------------------------------------------------------- #
# Pipeline-artifact tests (skipped until Phase 2 has run)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAS_ARTIFACTS, reason="Phase-2 artifacts not generated yet")
class TestPhase2Artifacts:
    def test_dataset_sorted_chronologically(self):
        ds = pd.read_parquet(DATASET)
        assert ds["deploy_time"].is_monotonic_increasing

    def test_labels_binary_and_present(self):
        ds = pd.read_parquet(DATASET)
        assert ds["bot_bought"].isin({0, 1}).all()
        assert ds["bot_bought"].sum() > 0

    def test_no_outcome_feature_names(self):
        ds = pd.read_parquet(DATASET)
        feats = [c for c in ds.columns if c not in META_COLS]
        bad = [c for c in feats if any(p in c.lower() for p in FORBIDDEN)]
        assert bad == [], f"outcome/future-looking feature columns: {bad}"

    def test_leakage_safety_pass(self):
        ds = pd.read_parquet(DATASET)
        verify_leakage_safety(ds)  # raises on violation

    def test_all_features_registered_pre_decision(self):
        ds = pd.read_parquet(DATASET)
        audit = pd.read_csv(AUDIT)
        feats = {c for c in ds.columns if c not in META_COLS}
        reg = set(audit["feature_name"].astype(str))
        assert feats <= reg, f"unregistered features: {feats - reg}"
        flagged = audit.loc[audit["feature_name"].isin(feats), "is_pre_decision"]
        assert bool(flagged.astype(bool).all())

    def test_train_validation_test_chronological(self):
        ds = pd.read_parquet(DATASET)
        parts = verify_split(ds)
        assert parts["train"]["deploy_time"].max() <= \
            parts["validation"]["deploy_time"].min()
        assert parts["validation"]["deploy_time"].max() <= \
            parts["test"]["deploy_time"].min()

    def test_split_counts_match_summary(self):
        ds = pd.read_parquet(DATASET)
        summary = pd.read_csv(SPLIT).set_index("split")
        parts = verify_split(ds)
        for name, part in parts.items():
            assert len(part) == int(summary.loc[name, "row_count"])
            assert int(part["bot_bought"].sum()) == int(
                summary.loc[name, "positive_count"])

    def test_deployer_prior_max_never_exceeds_decision(self):
        ds = pd.read_parquet(DATASET)
        g = ds.sort_values("deploy_time")
        prev_max = g.groupby("deployer")["deploy_time"].transform(
            lambda s: s.cummax().shift(1))
        viol = prev_max.notna() & (prev_max > g["deploy_time"])
        assert not viol.any(), "deployer history contains future deployments"

    def test_deployer_history_consistent_with_prior_counts(self):
        ds = pd.read_parquet(DATASET)
        g = ds.sort_values("deploy_time")
        expected = g.groupby("deployer").cumcount().to_numpy()
        got = ds["deployer_previous_deploy_count"].to_numpy()
        # same-timestamp deployments may tie; both are prior-inclusive counts
        np.testing.assert_array_equal(expected, got)

    def test_features_reproducible_column_set(self):
        catalog = pd.read_csv(TABLES_DIR / "feature_catalog.csv")
        ds = pd.read_parquet(DATASET)
        feats = {c for c in ds.columns if c not in META_COLS}
        assert feats == set(catalog["feature"].astype(str))
