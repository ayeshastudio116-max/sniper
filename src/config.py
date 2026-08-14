"""Central configuration for the Solana Sniper Bot Reverse-Engineering project.

All paths, the target wallet and pipeline constants live here so that every
module and the notebook stays reproducible and configurable. Values are loaded
from ``CONFIG.yaml`` (project root) when PyYAML is available; otherwise the
hard-coded defaults below are used.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def relpath(path: str | Path) -> str:
    """Render a path relative to the project root (for public-facing reports).

    Keeps machine-specific absolute paths out of generated markdown so the
    repository stays portable and does not leak the owner's filesystem layout.
    """
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)

# --------------------------------------------------------------------------- #
# Defaults (used when CONFIG.yaml cannot be parsed / PyYAML is missing)
# --------------------------------------------------------------------------- #
_DEFAULTS: dict[str, Any] = {
    "project": {
        "competition_id": "solana-sniper-bot-reverse-engineering",
        "target_wallet": "5brv79eFZ2rGprXNvqgVJBkBptkkw8GJX1XydJyZLyAr",
        "random_seed": 42,
    },
    "slot_time_seconds": 0.4,
    "paths": {
        "data_dir": "data",
        "outputs_dir": "outputs",
        "figures_dir": "outputs/figures",
        "tables_dir": "outputs/tables",
        "reports_dir": "outputs/reports",
        "models_dir": "outputs/models",
        "notebooks_dir": "notebooks",
        "tests_dir": "tests",
    },
    "data_hygiene": {"profile_sample_rows": 200_000,
                     "key_overlap_sample_rows": 50_000},
    "expectations": {"bot_bought": 16_000, "not_bought": 5_000_000},
    "split": {"train_fraction": 0.70, "validation_fraction": 0.15,
              "test_fraction": 0.15},
    "backtest": {"capital": 1000.0, "fee_per_trade": 0.0001,
                 "priority_fee": 0.0005, "slippage": 0.005},
}


def _load_config() -> dict[str, Any]:
    """Read CONFIG.yaml from the project root; merge over defaults.

    Returns merged dict. Never raises - any failure falls back to defaults and
    logs a warning so a broken YAML can never silently corrupt the run.
    """
    cfg_file = PROJECT_ROOT / "CONFIG.yaml"
    data: dict[str, Any] = {}
    if cfg_file.exists():
        try:
            import yaml  # optional dependency
            with cfg_file.open("r", encoding="utf-8") as fh:
                parsed = yaml.safe_load(fh) or {}
            data = parsed if isinstance(parsed, dict) else {}
        except Exception as exc:  # noqa: BLE001
            print(f"[config] WARNING: CONFIG.yaml unreadable ({exc}); "
                  "using built-in defaults.")
    merged: dict[str, Any] = {}
    for section, values in _DEFAULTS.items():
        if isinstance(values, dict) and isinstance(data.get(section), dict):
            merged[section] = {**values, **data[section]}
        else:
            merged[section] = data.get(section, values)
    return merged


_CFG = _load_config()
_PROJECT_CFG = _CFG["project"]
_PATHS = _CFG["paths"]
_HYGIENE = _CFG["data_hygiene"]
_EXPECTATIONS = _CFG["expectations"]
_SPLIT = _CFG["split"]
_BACKTEST = _CFG["backtest"]

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
DATA_DIR = PROJECT_ROOT / _PATHS["data_dir"]
OUTPUTS_DIR = PROJECT_ROOT / _PATHS["outputs_dir"]
FIGURES_DIR = OUTPUTS_DIR / _PATHS["figures_dir"].split("/")[-1]
TABLES_DIR = OUTPUTS_DIR / _PATHS["tables_dir"].split("/")[-1]
REPORTS_DIR = OUTPUTS_DIR / _PATHS["reports_dir"].split("/")[-1]
MODELS_DIR = OUTPUTS_DIR / _PATHS["models_dir"].split("/")[-1]
NOTEBOOKS_DIR = PROJECT_ROOT / _PATHS["notebooks_dir"]
TESTS_DIR = PROJECT_ROOT / _PATHS["tests_dir"]

for _d in (DATA_DIR, FIGURES_DIR, TABLES_DIR, REPORTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Competition constants
# --------------------------------------------------------------------------- #
TARGET_WALLET = str(_PROJECT_CFG["target_wallet"])
COMPETITION_ID = str(_PROJECT_CFG["competition_id"])

# Solana nominal slot time in seconds. USED ONLY for slot -> second conversion
# when timestamps are unavailable in the data; must be confirmed from the data
# (timestamps preferred over the nominal constant).
SLOT_TIME_SECONDS = float(_CFG["slot_time_seconds"])

RANDOM_SEED = int(_PROJECT_CFG["random_seed"])

# --------------------------------------------------------------------------- #
# Chronological split fractions (never a random split)
# --------------------------------------------------------------------------- #
TRAIN_FRACTION = float(_SPLIT["train_fraction"])
VALIDATION_FRACTION = float(_SPLIT["validation_fraction"])
TEST_FRACTION = float(_SPLIT["test_fraction"])

# --------------------------------------------------------------------------- #
# Data hygiene constants
# --------------------------------------------------------------------------- #
# Sample sizes for column-level value profiling (memory-safe on large tables).
PROFILE_SAMPLE_ROWS = int(_HYGIENE["profile_sample_rows"])
KEY_OVERLAP_SAMPLE_ROWS = int(_HYGIENE["key_overlap_sample_rows"])

# Expected class balance reported by the competition description.
EXPECTED_BOT_BOUGHT = int(_EXPECTATIONS["bot_bought"])
EXPECTED_NOT_BOUGHT = int(_EXPECTATIONS["not_bought"])

# --------------------------------------------------------------------------- #
# Backtest defaults (CLI overrides take precedence at runtime)
# --------------------------------------------------------------------------- #
BACKTEST_CAPITAL = float(_BACKTEST["capital"])
BACKTEST_FEE_PER_TRADE = float(_BACKTEST["fee_per_trade"])
BACKTEST_PRIORITY_FEE = float(_BACKTEST["priority_fee"])
BACKTEST_SLIPPAGE = float(_BACKTEST["slippage"])
