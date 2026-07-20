"""Aggregate individual rule results into a per-transaction risk score."""

from __future__ import annotations

import pandas as pd

from src.engine.rules import ALL_RULES, GROUND_TRUTH_COLUMNS, build_rule_context

# (inclusive lower bound, exclusive upper bound, label)
RISK_TIERS: list[tuple[int, int, str]] = [
    (0, 20, "Low"),
    (20, 45, "Medium"),
    (45, 70, "High"),
    (70, 101, "Critical"),
]

MAX_RISK_SCORE = 100


def _tier_for_score(score: int) -> str:
    for lo, hi, label in RISK_TIERS:
        if lo <= score < hi:
            return label
    return RISK_TIERS[-1][2]


def score_transactions(df: pd.DataFrame, employee_master: pd.DataFrame) -> pd.DataFrame:
    """Run every rule against every transaction and attach risk columns.

    `df` may contain the synthetic ground-truth columns (`is_fraud_actual`,
    `fraud_type`) for later evaluation — they are dropped before any rule
    sees the data, so the engine's flags are never influenced by the answer
    key it's being graded against.
    """
    scoring_input = df.drop(columns=[c for c in GROUND_TRUTH_COLUMNS if c in df.columns])
    context = build_rule_context(scoring_input, employee_master)

    risk_scores = []
    risk_tiers = []
    triggered_rule_ids = []
    flag_reasons = []

    for _, row in scoring_input.iterrows():
        results = [rule(row, context) for rule in ALL_RULES]
        triggered = [r for r in results if r.triggered]
        score = min(sum(r.weight for r in triggered), MAX_RISK_SCORE)

        risk_scores.append(score)
        risk_tiers.append(_tier_for_score(score))
        triggered_rule_ids.append(", ".join(r.rule_id for r in triggered))
        flag_reasons.append("; ".join(r.reason for r in triggered))

    scored = df.copy()
    scored["risk_score"] = risk_scores
    scored["risk_tier"] = risk_tiers
    scored["triggered_rules"] = triggered_rule_ids
    scored["flag_reasons"] = flag_reasons
    return scored
