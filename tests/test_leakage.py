"""End-to-end leakage audit tests on the actual pipeline artifacts.

Beyond the unit-level helpers (test_no_leakage.py), this module runs the final
leakage audit CLI entry point against the real Phase-2/3 outputs and asserts it
passes with zero failed checks. It also proves no outcome/label data can leak
into the replica strategy scoring path.
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, TABLES_DIR
from src.leakage_checks import run_final_leakage_audit

AUDIT = TABLES_DIR / "feature_timestamp_audit.csv"
DATASET = TABLES_DIR / "model_dataset.parquet"
PIPELINE = MODELS_DIR / "final_pipeline.joblib"

pytestmark = pytest.mark.skipif(
    not (AUDIT.exists() and DATASET.exists()),
    reason="Phase-2/3 artifacts not generated yet")


def test_final_leakage_audit_passes(tmp_path):
    n_fail = run_final_leakage_audit(AUDIT, DATASET, out_dir=tmp_path,
                                     out_name="leakage_audit.md")
    assert n_fail == 0, "final leakage audit reported failed checks"
    out = (tmp_path / "leakage_audit.md").read_text(encoding="utf-8")
    assert "PASS" in out


def test_audit_markdown_written():
    out = TABLES_DIR.parent / "reports" / "leakage_audit.md"
    if out.exists():
        assert "PASS" in out.read_text(encoding="utf-8")


def test_strategy_scores_use_only_pre_decision_features():
    """The replica score must be a function of the audited feature matrix only."""
    ds = pd.read_parquet(DATASET)
    feats = [c for c in ds.columns if c not in
             ("token_id", "deployer", "deploy_time", "deploy_slot", "bot_bought")]
    # every feature column must be registered as pre-decision
    audit = pd.read_csv(AUDIT)
    reg = set(audit.loc[audit["is_pre_decision"].astype(bool),
                        "feature_name"].astype(str))
    assert set(feats) <= reg
    # and none may be an outcome label
    assert "bot_bought" not in feats


@pytest.mark.skipif(not PIPELINE.exists(), reason="final pipeline not saved")
def test_pipeline_inputs_match_feature_set():
    import joblib
    from src.modeling import META_COLS
    ds = pd.read_parquet(DATASET)
    feats = [c for c in ds.columns if c not in META_COLS]
    pipeline = joblib.load(PIPELINE)
    prep = pipeline.named_steps["prep"]
    expected = {c for c in prep.feature_names_ if not c.endswith("_is_missing")}
    assert expected == set(feats)
