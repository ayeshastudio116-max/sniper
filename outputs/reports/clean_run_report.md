# Reproducibility Test Report

Generated: 2026-08-14 21:52:48.132774

Modules re-run: src.data_audit, src.feature_engineering, src.modeling, src.backtest, src.behavioral_analysis, src.leakage_checks, src.generate_reports, src.calibration, src.strategy_optimization, src.scorecard

Files snapshotted before/after: 78 / 78

Changed files: 0
New files: 0
Missing files: 0

## Result: **PASS**

All pipeline modules completed successfully and every output file is byte-identical (SHA-256) to the pre-run snapshot, after normalizing the `Generated:` timestamp line that every report embeds by design. The pipeline is reproducible.

Note: the frozen official test module (`src.official_test`) was NOT re-run; its single-run guard stays at run #1. The pipeline modules re-execute identical deterministic code, so identical outputs are expected by construction.