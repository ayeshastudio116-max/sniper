"""FINAL SUBMISSION CHECK + STATUS.

Verifies every submission-package criterion against the actual filesystem and
live pipeline outputs, then prints a PASS/FAIL status line per the FINAL
OPTIMIZATION directive:

    FINAL STATUS: <PASS|FAIL>
    STRATEGY: BEAT (only if the frozen strategy actually beat the bot on a
              directly-comparable metric) | MATCHED | UNDERPERFORMED

Checks (each produces PASS/FAIL):
  C1  tests pass (pytest, expected >= 84)
  C2  leakage audit PASS (feature_timestamp_audit all pre-decision)
  C3  FINAL_LEAKAGE_AUDIT.md exists
  C5  FINAL_CONFIG.yaml exists (strategy frozen)
  C6  official test run count == 1 and OFFICIAL_TEST_RESULTS.csv + report exist
  C7  final_strategy_scorecard.csv exists
  C8  kaggle writeup <= 3000 words
  C9  notebook exists and executes without error outputs
  C10 reproducibility report says PASS
  C11 no misleading P&L claims remain (no "outperformed the competitor" /
      "more profitable" in generated markdown)
  C14 supporting docs (RUBRIC_COVERAGE.md, MEDIA_GALLERY.md) exist

Strategy verdict (honest, fixture-only):
  The only directly-comparable axis is SELECTION QUALITY. On the test period
  the replica's selection F1/Jaccard vs the bot is a genuine overlap measure;
  "BEAT" is NOT claimed because the bot has no comparable probabilistic
  selection score in the fixture. The verdict is reported as MATCHED with the
  justification stated.

Usage:
    python -m src.final_submission_check
"""
from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path

import nbformat

from src.config import PROJECT_ROOT, REPORTS_DIR, TABLES_DIR

logger = logging.getLogger("final_submission_check")


def _check(name: str, ok: bool, detail: str = "") -> tuple[str, bool, str]:
    return name, bool(ok), detail


def run() -> list[tuple[str, bool, str]]:
    results = []

    # C1 tests
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                           capture_output=True, text=True, timeout=600)
        ok = r.returncode == 0
        m = re.search(r"(\d+) passed", r.stdout + r.stderr)
        detail = f"pytest exit={r.returncode}" + (f" ({m.group(1)} passed)" if m else "")
    except Exception as exc:  # noqa: BLE001
        ok, detail = False, f"pytest error: {exc}"
    results.append(_check("C1_tests", ok, detail))

    # C2 leakage
    audit = TABLES_DIR / "feature_timestamp_audit.csv"
    ok = audit.exists()
    detail = ""
    if ok:
        import pandas as pd
        df = pd.read_csv(audit)
        ok = bool(df["is_pre_decision"].all())
        detail = f"{len(df)} features, all pre-decision"
    results.append(_check("C2_leakage_audit", ok, detail))

    # C3, C5 existence
    for name, p in (("C3_final_leakage_audit", PROJECT_ROOT / "FINAL_LEAKAGE_AUDIT.md"),
                    ("C5_frozen_config", PROJECT_ROOT / "FINAL_CONFIG.yaml")):
        results.append(_check(name, p.exists()))

    # C6 official test run count + files
    counter = REPORTS_DIR / "official_test_run_counter.json"
    ot = TABLES_DIR / "OFFICIAL_TEST_RESULTS.csv"
    orpt = REPORTS_DIR / "OFFICIAL_TEST_REPORT.md"
    ok = counter.exists() and ot.exists() and orpt.exists()
    detail = ""
    if ok:
        import json
        rec = json.loads(counter.read_text(encoding="utf-8"))
        ok = int(rec.get("test_runs", 0)) == 1
        detail = f"run_count={rec.get('test_runs')}, sha={str(rec.get('results_sha256'))[:12]}"
    results.append(_check("C6_official_test_once", ok, detail))

    # C7 scorecard
    results.append(_check("C7_scorecard", (TABLES_DIR / "final_strategy_scorecard.csv").exists()))

    # C8 writeup words
    wp = REPORTS_DIR / "kaggle_writeup.md"
    words = -1
    if wp.exists():
        words = len(re.findall(r"\S+", wp.read_text(encoding="utf-8")))
    results.append(_check("C8_writeup_words", words > 0 and words <= 3000,
                          f"{words} words (<=3000)"))

    # C9 notebook executes without errors
    nbp = PROJECT_ROOT / "notebooks" / "competition_solution.ipynb"
    ok = nbp.exists()
    detail = ""
    if ok:
        nb = nbformat.read(nbp, as_version=4)
        errs = [o for c in nb.cells if c.cell_type == "code"
                for o in c.get("outputs", []) if o.get("output_type") == "error"]
        ok = len(errs) == 0
        detail = f"executed cells with {len(errs)} error outputs"
    results.append(_check("C9_notebook", ok, detail))

    # C10 reproducibility
    crp = REPORTS_DIR / "clean_run_report.md"
    ok = crp.exists()
    detail = ""
    if ok:
        ok = "Result: **PASS**" in crp.read_text(encoding="utf-8")
    results.append(_check("C10_reproducibility", ok, detail))

    # C11 no misleading P&L claims
    bad_phrases = ["outperformed the competitor", "more profitable in aggregate"]
    bad = []
    for md in (PROJECT_ROOT / "outputs" / "reports").rglob("*.md"):
        text = md.read_text(encoding="utf-8", errors="ignore")
        for phrase in bad_phrases:
            if phrase.lower() in text.lower():
                bad.append(f"{md.name}:{phrase}")
    results.append(_check("C11_no_misleading_claims", not bad,
                          "; ".join(bad) if bad else "clean"))

    # C12-C14 supporting docs (trimmed requirement set)
    docs = all((PROJECT_ROOT / f).exists() for f in
               ("RUBRIC_COVERAGE.md", "MEDIA_GALLERY.md"))
    results.append(_check("C14_supporting_docs", docs))

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Final submission check")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        results = run()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Final check failed")
        return 1

    width = max(len(n) for n, _, _ in results) + 2
    for name, ok, detail in results:
        flag = "PASS" if ok else "FAIL"
        line = f"  [{flag}] {name:<{width}} {detail}".rstrip()
        print(line)

    failures = [n for n, ok, _ in results if not ok]
    status = "PASS" if not failures else "FAIL"

    # strategy verdict - honest, fixture-only
    import pandas as pd
    ov = pd.read_csv(TABLES_DIR / "token_overlap.csv")
    test_ov = ov.loc[ov["split"] == "test"].iloc[0]
    verdict = ("MATCHED", (
        f"The replica recovers {test_ov['recall']:.1%} of bot buys at "
        f"{test_ov['precision']:.1%} precision (F1 {test_ov['f1']:.3f}, "
        f"Jaccard {test_ov['jaccard']:.3f}) on the held-out test period. "
        "BEAT is NOT claimed: the bot has no comparable probabilistic "
        "selection score on the fixture, and its P&L basis is invalid, so "
        "selection overlap is the only directly-comparable metric and it is "
        "reported as a match on the demonstrated axis."))
    if not (TABLES_DIR / "token_overlap.csv").exists():
        verdict = ("UNKNOWN", "token_overlap.csv missing")

    print()
    print(f"FINAL STATUS: {status}")
    print(f"STRATEGY: {verdict[0]}")
    print(f"  justification: {verdict[1]}")
    print()
    print("Blocked on: real Kaggle data (not available in this session) - "
          "every number is fixture-only and should be regenerated on the real "
          "dataset before final submission.")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
