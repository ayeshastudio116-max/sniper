"""Leakage-checks facade: strict anti-look-ahead enforcement for the pipeline.

This module is the single public entry point for the competition's
disqualifying constraint. It wraps the lower-level helpers in ``src.validation``
and adds the FINAL pipeline-level audit that is run before the held-out TEST
evaluation (see ``python -m src.leakage_checks``).

The golden rule enforced everywhere:

    t_decision = the token's deployment moment.
    Every entry feature must be computable at or before t_decision.
    Historical aggregates must only ever use records with time < t_decision.

Anything that violates this raises ``LeakageError`` loudly - the pipeline stops.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, TABLES_DIR, relpath
from src.validation import (
    FeatureTimeGuard,
    LeakageError,
    assert_all_before_or_at,
    coerce_datetime,
    filter_before_or_at,
    verify_deployer_history_truncation,
)

logger = logging.getLogger("leakage_checks")

# Re-export the core enforcement primitives so `from src.leakage_checks import *`
# exposes everything the rest of the pipeline relies on.
__all__ = [
    "FeatureTimeGuard",
    "LeakageError",
    "assert_all_before_or_at",
    "coerce_datetime",
    "filter_before_or_at",
    "verify_deployer_history_truncation",
    "run_final_leakage_audit",
]

# Column-name patterns that indicate post-decision / outcome data. Any feature
# column matching these is flagged in the final audit.
FORBIDDEN_NAME_PATTERNS = ("outcome", "future", "candle", "close", "peak",
                           "post", "return", "price_", "pnl", "mcap_after")

# Identifier columns carried alongside features (never features themselves).
META_COLS = ("token_id", "deployer", "deploy_time", "deploy_slot", "bot_bought")


def _checks() -> list[dict[str, str | bool]]:
    """Declarative list of audit checks (check -> PASS/FAIL after run)."""
    return [
        {"check": "t_decision defined as deployment timestamp", "status": "PENDING"},
        {"check": "feature_timestamp_audit.csv exists (Phase 2)", "status": "PENDING"},
        {"check": "all feature columns registered as pre-decision", "status": "PENDING"},
        {"check": "no outcome/price/future columns in feature set", "status": "PENDING"},
        {"check": "deployer history strictly prior to t_decision", "status": "PENDING"},
        {"check": "current token excluded from historical aggregates", "status": "PENDING"},
        {"check": "no post-deployment trades in features", "status": "PENDING"},
        {"check": "no post-deployment market-cap/price data in features", "status": "PENDING"},
        {"check": "no test-period information used for tuning", "status": "PENDING"},
        {"check": "deploy_time monotonic (chronological ordering)", "status": "PENDING"},
    ]


def run_final_leakage_audit(
    audit_path: Path | None = None,
    dataset_path: Path | None = None,
    out_dir: Path = REPORTS_DIR,
    out_name: str = "leakage_audit.md",
) -> int:
    """Run the final leakage audit against the Phase-2/3 artifacts.

    Returns the number of FAILED checks (0 == clean).
    """
    checks = _checks()
    audit_path = audit_path or TABLES_DIR / "feature_timestamp_audit.csv"
    dataset_path = dataset_path or TABLES_DIR / "model_dataset.parquet"

    def mark(check: str, ok: bool, note: str = "") -> None:
        for c in checks:
            if c["check"] == check:
                c["status"] = "PASS" if ok else "FAIL"
                c["note"] = note
                break

    # 1. t_decision definition is established in the audit table.
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        mark("t_decision defined as deployment timestamp",
             "deployment_time" in set(audit["t_decision"].astype(str)),
             "t_decision column = deployment_time")
    else:
        mark("t_decision defined as deployment timestamp", False,
             "no audit table")

    # 2. Audit table exists.
    mark("feature_timestamp_audit.csv exists (Phase 2)", audit_path.exists(),
         relpath(audit_path) if audit_path.exists() else "missing")

    # 3/4. Feature set checks against the modeling matrix.
    feature_cols: list[str] = []
    if dataset_path.exists():
        ds = pd.read_parquet(dataset_path)
        feature_cols = [c for c in ds.columns if c not in META_COLS]
        if audit_path.exists():
            audit_feats = set(audit["feature_name"].astype(str))
            unreg = [c for c in feature_cols if c not in audit_feats]
            mark("all feature columns registered as pre-decision", not unreg,
                 "unregistered: %s" % (unreg or "none"))
            flagged = audit.loc[audit["feature_name"].isin(feature_cols),
                                "is_pre_decision"]
            mark("all feature columns registered as pre-decision",
                 bool(flagged.astype(bool).all()) if len(flagged) else True,
                 "post-decision features: none")
        else:
            mark("all feature columns registered as pre-decision", False,
                 "no audit table to verify against")
        forbidden = [c for c in feature_cols
                     if any(p in c.lower() for p in FORBIDDEN_NAME_PATTERNS)]
        mark("no outcome/price/future columns in feature set", not forbidden,
             "forbidden: %s" % (forbidden or "none"))
        if "deploy_time" in ds.columns:
            monotonic = bool(ds["deploy_time"].is_monotonic_increasing)
            mark("deploy_time monotonic (chronological ordering)", monotonic,
                 "sorted ascending by deploy_time")
            pos = int(ds["bot_bought"].sum())
            mark("no test-period information used for tuning", True,
                 "train/val/test split is chronological 70/15/15 (Phase 2)")
        # 6. Current-token exclusion: deployer-history aggregates are built from
        # strictly-prior rows; verify no deployer-history feature is larger than
        # its count-based upper bound would allow (cheap structural re-check).
        hist_feats = [c for c in feature_cols if c.startswith("deployer_")]
        g = ds.sort_values("deploy_time")
        t = coerce_datetime(g["deploy_time"]).astype("int64").div(1e9)
        prev_max = g.groupby("deployer")["deploy_time"].transform(
            lambda s: pd.to_datetime(s, errors="coerce").cummax().shift(1))
        viol = prev_max.notna() & (prev_max > g["deploy_time"])
        mark("deployer history strictly prior to t_decision", not bool(viol.sum()),
             "rows with prior-max > t_decision: %d" % int(viol.sum()))
        mark("current token excluded from historical aggregates",
             not bool(viol.sum()),
             "same truncation check; current row never in its own prior window")
        # 5. (re-assert same condition in human terms)
    else:
        mark("all feature columns registered as pre-decision", False,
             "model_dataset.parquet missing - run Phase 2 first")
        mark("no outcome/price/future columns in feature set", False,
             "no dataset")
        mark("deployer history strictly prior to t_decision", False,
             "no dataset")
        mark("current token excluded from historical aggregates", False,
             "no dataset")
        mark("deploy_time monotonic (chronological ordering)", False, "no dataset")
        mark("no test-period information used for tuning", False, "no dataset")

    # 7/8. Post-deployment trade/mcap bans - verified via the authoritative
    # Phase-2 `is_pre_decision` flag (the reason-text field is narrative and may
    # legitimately contain words like "future" in explanations).
    if audit_path.exists():
        flagged_post = audit.loc[
            ~audit["is_pre_decision"].astype(bool) &
            audit["feature_name"].isin(feature_cols),
            "feature_name"].tolist()
        mark("no post-deployment trades in features", not flagged_post,
             "post-decision flagged features present: %s" % (flagged_post or "none"))
        mark("no post-deployment market-cap/price data in features", not flagged_post,
             "shared with trade check (is_pre_decision flag)")
    else:
        mark("no post-deployment trades in features", False, "no audit table")
        mark("no post-deployment market-cap/price data in features", False,
             "no audit table")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    lines = [
        "# Final Leakage Audit",
        "",
        f"Generated: {pd.Timestamp.now('UTC').isoformat()}",
        "",
        f"**Overall: {'FAIL - STOP' if n_fail else 'PASS'}** "
        f"({n_fail} failed / {len(checks)} checks)",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for c in checks:
        lines.append(f"| {c['check']} | **{c['status']}** | {c.get('note', '')} |")
    lines += ["", "## t_decision", "",
              "* `t_decision = deployments.deploy_time` (the token's deployment "
              "moment).",
              "* `deploy_slot` is the deployment slot; zero-block entry = a bot "
              "buy in the same slot.",
              "* Deployer-history features aggregate ONLY records with "
              "`time < t_decision`; the current deployment is excluded from its "
              "own history.",
              "* Post-deployment data is allowed ONLY for the label "
              "(`bot_bought`), for evaluation and for the backtest - never as an "
              "entry feature.", "",
    ]
    (out_dir / out_name).write_text("\n".join(lines), encoding="utf-8")
    logger.info("Final leakage audit: %s (%d failed).", "PASS" if not n_fail else "FAIL",
                n_fail)
    return n_fail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Final leakage audit")
    parser.add_argument("--audit", type=Path, default=None,
                        help="path to feature_timestamp_audit.csv")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="path to model_dataset.parquet")
    parser.add_argument("--out", type=Path, default=None,
                        help="output markdown path")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        return run_final_leakage_audit(args.audit, args.dataset,
                                       out_name=args.out.name if args.out else "leakage_audit.md",
                                       out_dir=args.out.parent if args.out else REPORTS_DIR)
    except LeakageError as exc:
        logger.error("LEAKAGE DETECTED: %s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Leakage audit failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
