"""Tests for Phase 3 modeling helpers (threshold sweep, preprocessing, leakage)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from src.preprocess import FeaturePreprocessor


def test_threshold_sweep_matches_sklearn():
    from src.modeling import threshold_sweep

    rng = np.random.default_rng(0)
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0])
    s = rng.uniform(0, 1, len(y))
    grid = np.linspace(0, 1, 51)
    rows = pd.DataFrame(threshold_sweep(pd.Series(y), s, grid))
    for _, row in rows.iterrows():
        t = row["threshold"]
        yp = (s >= t).astype(int)
        assert row["precision"] == pytest.approx(
            precision_score(y, yp, zero_division=0), abs=1e-6)
        assert row["recall"] == pytest.approx(
            recall_score(y, yp, zero_division=0), abs=1e-6)
        assert row["f1"] == pytest.approx(
            f1_score(y, yp, zero_division=0), abs=1e-6)
        assert row["predicted_positives"] == int(yp.sum())


def test_preprocessor_train_only_stats():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0],
                      "b": [0.0, 1.0, 0.0, 1.0],
                      "c": [np.nan, np.nan, np.nan, np.nan]})
    prep = FeaturePreprocessor(missing_indicators=True)
    prep.fit(X)
    assert prep.indicator_cols_ == ["a", "c"]
    out = prep.transform(X)
    assert list(out.columns) == ["a", "b", "c", "a_is_missing", "c_is_missing"]
    assert out.shape == (4, 5)
    # NaN imputed with the train median of 'a' (= 2.0), then standardized
    a_idx = list(out.columns).index("a")
    expected = (2.0 - prep.scaler_.mean_[a_idx]) / prep.scaler_.scale_[a_idx]
    assert np.isclose(out.loc[2, "a"], expected)
    assert not out["a"].isna().any()
    assert not out["b"].isna().any()
    # fully-missing 'c' stays finite (filled 0.0), never NaN
    assert np.isfinite(out["c"]).all()
    # missing indicator differentiates the missing row from present rows
    assert out.loc[2, "a_is_missing"] != out.loc[0, "a_is_missing"]
    # transform on a new frame with a missing value in a non-indicator col 'b'
    X2 = X.copy()
    X2.loc[0, "b"] = np.nan
    out2 = prep.transform(X2)
    assert out2["b"].isna().sum() == 0  # median-imputed, no new indicator column


@pytest.mark.skipif(not (pytest.importorskip("src.modeling") and
                         (__import__("pathlib").Path("outputs/tables/model_dataset.parquet").exists())),
                    reason="Phase-2 outputs not present")
def test_verify_leakage_and_split_on_outputs():
    from src.modeling import load_dataset, verify_leakage_safety, verify_split
    ds = load_dataset()
    verify_leakage_safety(ds)
    parts = verify_split(ds)
    assert set(parts) == {"train", "validation", "test"}
    assert len(parts["train"]) + len(parts["validation"]) + len(parts["test"]) == len(ds)
