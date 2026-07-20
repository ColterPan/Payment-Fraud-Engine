"""Convenience CLI: (re)generate synthetic AP data if it's missing, run the
fraud-detection pipeline against it, and print a summary.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --regenerate   # force fresh synthetic data
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generation.generate_ap_data import EMPLOYEE_MASTER_PATH, OUTPUT_PATH
from src.data_generation.generate_ap_data import main as generate_data
from src.engine.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the synthetic dataset even if it already exists.",
    )
    args = parser.parse_args()

    if args.regenerate or not OUTPUT_PATH.exists() or not EMPLOYEE_MASTER_PATH.exists():
        logger.info("Generating synthetic AP data...")
        generate_data()

    logger.info("Running fraud-detection pipeline...")
    summary = run_pipeline()

    logger.info("")
    logger.info("=== Pipeline Summary ===")
    logger.info("Total transactions:     %s", f"{summary.total_transactions:,}")
    logger.info("Flagged for review:     %s", f"{summary.flagged_count:,}")
    logger.info("Dollar amount flagged:  $%s", f"{summary.flagged_dollar_amount:,.2f}")
    for tier in ("Critical", "High", "Medium", "Low"):
        logger.info("  %-9s %s", tier + ":", f"{summary.tier_counts.get(tier, 0):,}")
    if summary.precision is not None:
        logger.info("Precision vs. ground truth: %.1f%%", summary.precision * 100)
        logger.info("Recall vs. ground truth:    %.1f%%", summary.recall * 100)


if __name__ == "__main__":
    main()
