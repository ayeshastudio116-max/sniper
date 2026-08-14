"""Download the real competition data from Kaggle.

The project currently runs on the SYNTHETIC FIXTURE dataset (see README). When
a Kaggle account is available, this script pulls the actual competition files:

    python scripts/download_kaggle_data.py

Requirements
------------
* Kaggle API credentials installed at ``~/.kaggle/kaggle.json`` (or
  ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` env vars).
* The competition must be accepting submissions.

If credentials are missing the script exits with code 2 and clear instructions;
it never guesses or fabricates a download.
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

from src.config import COMPETITION_ID, DATA_DIR

logger = logging.getLogger("download_kaggle_data")

COMPETITION_URL = f"https://www.kaggle.com/competitions/{COMPETITION_ID}"


def _credentials_present() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        return True
    return bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download competition data from Kaggle")
    parser.add_argument("--data", type=Path, default=DATA_DIR,
                        help="directory to write the downloaded files into")
    parser.add_argument("--overwrite", action="store_true",
                        help="delete existing files in --data first")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    if not _credentials_present():
        logger.error(
            "Kaggle credentials not found.\n"
            "  1. Sign in at https://www.kaggle.com\n"
            "  2. Create an API token at https://www.kaggle.com/settings -> API\n"
            "  3. Place kaggle.json in %s\n"
            "     (or export KAGGLE_USERNAME and KAGGLE_KEY)\n"
            "Then re-run this script.", Path.home() / ".kaggle"
        )
        return 2

    args.data.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for p in args.data.glob("*"):
            p.unlink()
        logger.info("Cleared %s", args.data)

    cmd = ["kaggle", "competitions", "download", "-c", COMPETITION_ID,
           "-p", str(args.data)]
    logger.info("Downloading competition '%s' into %s ...", COMPETITION_ID, args.data)
    logger.info("If this is a private/not-started competition, use the browser "
                "download instead: %s", COMPETITION_URL)
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        logger.error("`kaggle` CLI not installed. Run: pip install kaggle")
        return 3
    except subprocess.CalledProcessError as exc:
        logger.error("Download failed with exit code %s. Verify access to %s "
                     "and try again.", exc.returncode, COMPETITION_URL)
        return 4

    # Unzip any archive downloaded by the CLI.
    zips = list(args.data.glob("*.zip"))
    for z in zips:
        try:
            import zipfile
            with zipfile.ZipFile(z) as zf:
                zf.extractall(args.data)
            logger.info("Extracted %s", z.name)
            z.unlink()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not extract %s: %s", z.name, exc)

    logger.info("Done. Files now in %s:", args.data)
    for p in sorted(args.data.iterdir()):
        logger.info("  %s", p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
