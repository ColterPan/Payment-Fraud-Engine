"""Orchestrates the AP fraud-detection pipeline: read raw transactions,
score them against the rule engine, write scored + flagged-for-review
outputs, and (when ground-truth labels are present) report precision/recall
so the engine's effectiveness is measurable, not just plausible-looking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.engine.scoring import score_transactions

RAW_TRANSACTIONS_PATH = Path("data/raw/ap_transactions.csv")
EMPLOYEE_MASTER_PATH = Path("data/raw/employee_master.csv")
SCORED_OUTPUT_PATH = Path("data/processed/ap_transactions_scored.csv")
FLAGGED_OUTPUT_PATH = Path("data/processed/flagged_for_review.csv")

# Transactions at these risk tiers are surfaced to a human reviewer.
FLAG_FOR_REVIEW_TIERS = {"High", "Critical"}


@dataclass(frozen=True)
class PipelineSummary:
    total_transactions: int
    flagged_count: int
    flagged_dollar_amount: float
    tier_counts: dict[str, int]
    precision: float | None
    recall: float | None


def run_pipeline(
    raw_path: Path = RAW_TRANSACTIONS_PATH,
    employee_master_path: Path = EMPLOYEE_MASTER_PATH,
    scored_output_path: Path = SCORED_OUTPUT_PATH,
    flagged_output_path: Path = FLAGGED_OUTPUT_PATH,
) -> PipelineSummary:
    raw = pd.read_csv(raw_path)
    employee_master = pd.read_csv(employee_master_path)

    scored = score_transactions(raw, employee_master)

    scored_output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(scored_output_path, index=False)

    flagged = scored[scored["risk_tier"].isin(FLAG_FOR_REVIEW_TIERS)].sort_values(
        "risk_score", ascending=False
    )
    flagged.to_csv(flagged_output_path, index=False)

    tier_counts = scored["risk_tier"].value_counts().to_dict()
    if "is_fraud_actual" in scored.columns:
        precision, recall = _precision_recall(scored)
    else:
        precision = recall = None

    return PipelineSummary(
        total_transactions=len(scored),
        flagged_count=len(flagged),
        flagged_dollar_amount=float(flagged["amount"].sum()) if len(flagged) else 0.0,
        tier_counts=tier_counts,
        precision=precision,
        recall=recall,
    )


def _precision_recall(scored: pd.DataFrame) -> tuple[float, float]:
    predicted_positive = scored["risk_tier"].isin(FLAG_FOR_REVIEW_TIERS)
    actual_positive = scored["is_fraud_actual"].astype(bool)

    true_positives = int((predicted_positive & actual_positive).sum())
    predicted_count = int(predicted_positive.sum())
    actual_count = int(actual_positive.sum())

    precision = true_positives / predicted_count if predicted_count else 0.0
    recall = true_positives / actual_count if actual_count else 0.0
    return precision, recall
