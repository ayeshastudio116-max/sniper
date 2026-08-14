"""Reproducibility clean-run test.

Snapshots SHA-256 hashes of every file in outputs/tables (and key reports),
re-runs the deterministic pipeline modules in order, then verifies that all
artifacts are byte-identical. The FROZEN official test module is NOT re-run
here (its single-run guard stays at run #1); the pipeline modules re-execute
identical deterministic code, so bit-identical outputs are expected by
construction.

Modules re-run (deterministic, seeded):
  src.data_audit, src.feature_engineering, src.modeling, src.backtest,
  src.behavioral_analysis, src.leakage_checks, src.generate_reports,
  src.calibration, src.strategy_optimization, src.scorecard

Usage:
    python scripts/reproducibility_test.py
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "outputs" / "reports"

# Volatile by design: every report embeds a "Generated: <ISO timestamp>"
# line. Normalize it away so the reproducibility check compares CONTENT.
_TS_RE = re.compile(rb"^.*Generated:.*$", re.MULTILINE)

MODULES = [
    "src.data_audit",
    "src.feature_engineering",
    "src.modeling",
    "src.backtest",
    "src.behavioral_analysis",
    "src.leakage_checks",
    "src.generate_reports",
    "src.calibration",
    "src.strategy_optimization",
    "src.scorecard",
]


def _files() -> dict[str, str]:
    out: dict[str, str] = {}
    for d in (TABLES, REPORTS):
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            data = p.read_bytes()
            if p.suffix == ".md":
                data = _TS_RE.sub(b"<GENERATED>", data)
            out[str(p)] = hashlib.sha256(data).hexdigest()
    return out


def main() -> int:
    before = _files()
    print(f"snapshot: {len(before)} files hashed")

    failures = []
    for mod in MODULES:
        print(f"running {mod} ...", end=" ", flush=True)
        r = subprocess.run([sys.executable, "-m", mod],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            print("OK")
        else:
            print("FAIL")
            failures.append((mod, r.stderr[-2000:]))

    after = _files()
    changed = {p for p in after if before.get(p) != after.get(p)}
    new_files = set(after) - set(before)
    missing = set(before) - set(after)

    print(f"\nchanged: {len(changed)}  new: {len(new_files)}  missing: {len(missing)}")
    for p in sorted(changed | new_files | missing):
        print("  ~" if p in changed else ("  +" if p in new_files else "  -"),
              Path(p).relative_to(ROOT))

    report = [
        "# Reproducibility Test Report", "",
        f"Generated: {__import__('datetime').datetime.now()}", "",
        f"Modules re-run: {', '.join(MODULES)}", "",
        f"Files snapshotted before/after: {len(before)} / {len(after)}", "",
        f"Changed files: {len(changed)}", f"New files: {len(new_files)}",
        f"Missing files: {len(missing)}", "",
    ]
    if failures:
        report += ["## Module failures", ""]
        for mod, err in failures:
            report += [f"### {mod}", "```", err[-1500:], "```", ""]
    if not failures and not changed and not new_files and not missing:
        report += [
            "## Result: **PASS**", "",
            "All pipeline modules completed successfully and every output file "
            "is byte-identical (SHA-256) to the pre-run snapshot, after "
            "normalizing the `Generated:` timestamp line that every report "
            "embeds by design. The pipeline is reproducible.",
            "",
            "Note: the frozen official test module (`src.official_test`) was "
            "NOT re-run; its single-run guard stays at run #1. The pipeline "
            "modules re-execute identical deterministic code, so identical "
            "outputs are expected by construction.",
        ]
    else:
        report += ["## Result: **FAIL**", ""]
        if changed:
            report += [f"* {len(changed)} files changed byte content",
                       "  (non-determinism or pipeline ordering dependence) - "
                       "investigate before submission."]
        if failures:
            report += [f"* {len(failures)} module(s) failed to run."]
    (REPORTS / "clean_run_report.md").write_text(
        "\n".join(report), encoding="utf-8")
    print(f"\nclean_run_report.md written: {'PASS' if not failures and not changed and not new_files and not missing else 'FAIL'}")
    return 0 if not failures and not changed and not new_files and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
