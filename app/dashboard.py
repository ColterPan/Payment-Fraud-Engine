"""Streamlit dashboard for the Payment Fraud Engine.

Shows the AP transaction log before the rule engine runs (the raw feed an AP
team would actually see) and after (risk-scored, with flagged transactions
and why they were flagged). A separate "Detection Accuracy" tab compares the
engine's flags against the synthetic ground-truth labels — something only
possible because this is a demo dataset with known answers.

Run with: streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generation.generate_ap_data import main as generate_data
from src.engine.pipeline import (
    EMPLOYEE_MASTER_PATH,
    FLAG_FOR_REVIEW_TIERS,
    RAW_TRANSACTIONS_PATH,
    SCORED_OUTPUT_PATH,
    run_pipeline,
)

st.set_page_config(page_title="Payment Fraud Engine", page_icon=":mag:", layout="wide")

# Status palette — semantically exact fit for risk tiers (good/warning/serious/critical).
TIER_ORDER = ["Low", "Medium", "High", "Critical"]
TIER_COLORS = {"Low": "#0ca30c", "Medium": "#fab219", "High": "#ec835a", "Critical": "#d03b3b"}

# Categorical palette — order is the validated CVD-safety mechanism, never reorder.
CATEGORICAL = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]

GROUND_TRUTH_COLUMNS = ["is_fraud_actual", "fraud_type"]


@st.cache_data(show_spinner="Scoring AP transactions...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not RAW_TRANSACTIONS_PATH.exists() or not EMPLOYEE_MASTER_PATH.exists():
        generate_data()
    run_pipeline()
    raw = pd.read_csv(RAW_TRANSACTIONS_PATH)
    scored = pd.read_csv(SCORED_OUTPUT_PATH)
    return raw, scored


def main() -> None:
    st.title(":mag: Payment Fraud Engine")
    st.caption(
        "Synthetic Accounts Payable data · rule-based fraud scoring · before vs. after. "
        "All data on this page is generated (Faker, fixed seed) — no real vendors, employees, or transactions."
    )

    with st.sidebar:
        st.header("Dataset")
        if st.button("Regenerate synthetic data", help="Generates a fresh dataset and re-runs the engine"):
            load_data.clear()
            generate_data()
            run_pipeline()
            st.rerun()
        st.caption(
            "Rule thresholds and weights are illustrative — see docs/fraud_rules_catalog.md. "
            "This is an educational/portfolio project, not a production fraud tool."
        )

    raw, scored = load_data()

    tab_before, tab_after, tab_accuracy = st.tabs(
        ["Before — Raw AP Log", "After — Scored & Flagged", "Detection Accuracy"]
    )

    with tab_before:
        render_before(raw)
    with tab_after:
        render_after(scored)
    with tab_accuracy:
        render_accuracy(scored)


def render_before(raw: pd.DataFrame) -> None:
    st.subheader("Raw AP transaction log")
    st.caption("What an AP team would see before any fraud analysis runs — no risk scoring yet.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total transactions", f"{len(raw):,}")
    col2.metric("Total dollar volume", f"${raw['amount'].sum():,.0f}")
    col3.metric("Unique vendors", f"{raw['vendor_id'].nunique():,}")

    display_cols = [c for c in raw.columns if c not in GROUND_TRUTH_COLUMNS]
    st.dataframe(raw[display_cols], use_container_width=True, height=420)


def render_after(scored: pd.DataFrame) -> None:
    flagged = scored[scored["risk_tier"].isin(FLAG_FOR_REVIEW_TIERS)].sort_values("risk_score", ascending=False)

    st.subheader("Scored AP transaction log")
    st.caption("Every transaction now has a risk score, tier, and the specific rules that triggered.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Flagged for review", f"{len(flagged):,}")
    col2.metric("Dollar amount flagged", f"${flagged['amount'].sum():,.0f}")
    col3.metric("Critical-risk transactions", f"{(scored['risk_tier'] == 'Critical').sum():,}")
    col4.metric("% of transactions flagged", f"{len(flagged) / len(scored):.1%}")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(_risk_tier_chart(scored), use_container_width=True)
    with chart_col2:
        st.plotly_chart(_triggered_rule_chart(flagged), use_container_width=True)

    st.subheader("Flagged transactions (High & Critical risk)")
    display_cols = [
        "transaction_id",
        "vendor_name",
        "amount",
        "department",
        "submitted_by",
        "approved_by",
        "risk_score",
        "risk_tier",
        "flag_reasons",
    ]
    st.dataframe(flagged[display_cols], use_container_width=True, height=420)
    st.download_button(
        "Download flagged transactions (CSV)",
        flagged[[c for c in scored.columns if c not in GROUND_TRUTH_COLUMNS]].to_csv(index=False),
        file_name="flagged_for_review.csv",
        mime="text/csv",
    )


def render_accuracy(scored: pd.DataFrame) -> None:
    st.subheader("Detection accuracy vs. synthetic ground truth")
    st.caption(
        "Only possible because this is synthetic data with known fraud labels — "
        "a real deployment wouldn't have an answer key to grade itself against."
    )

    predicted = scored["risk_tier"].isin(FLAG_FOR_REVIEW_TIERS)
    actual = scored["is_fraud_actual"].astype(bool)
    true_positives = int((predicted & actual).sum())
    false_positives = int((predicted & ~actual).sum())
    false_negatives = int((~predicted & actual).sum())
    true_negatives = int((~predicted & ~actual).sum())
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision", f"{precision:.1%}", help="Of everything flagged, how much was actually fraud")
    col2.metric("Recall", f"{recall:.1%}", help="Of all actual fraud, how much did the engine catch")
    col3.metric("True positives", f"{true_positives:,}")
    col4.metric("False positives", f"{false_positives:,}")

    st.plotly_chart(_fraud_type_detection_chart(scored), use_container_width=True)

    st.subheader("Confusion matrix")
    confusion = pd.DataFrame(
        [[true_negatives, false_positives], [false_negatives, true_positives]],
        index=["Actual: Legitimate", "Actual: Fraud"],
        columns=["Predicted: Not Flagged", "Predicted: Flagged"],
    )
    st.dataframe(confusion, use_container_width=True)


def _risk_tier_chart(scored: pd.DataFrame):
    counts = scored["risk_tier"].value_counts().reindex(TIER_ORDER, fill_value=0).reset_index()
    counts.columns = ["risk_tier", "count"]
    fig = px.bar(
        counts,
        x="risk_tier",
        y="count",
        color="risk_tier",
        color_discrete_map=TIER_COLORS,
        category_orders={"risk_tier": TIER_ORDER},
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        title="Transactions by risk tier",
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Transactions",
    )
    return fig


def _triggered_rule_chart(flagged: pd.DataFrame):
    rule_counts = (
        flagged["triggered_rules"].str.split(", ").explode().value_counts().head(8).sort_values().reset_index()
    )
    rule_counts.columns = ["rule", "count"]
    fig = px.bar(
        rule_counts,
        x="count",
        y="rule",
        orientation="h",
        text="count",
        color_discrete_sequence=[CATEGORICAL[0]],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        title="Most common rules triggered (flagged transactions)",
        yaxis_title=None,
        xaxis_title="Occurrences",
    )
    return fig


def _fraud_type_detection_chart(scored: pd.DataFrame):
    fraud = scored[scored["is_fraud_actual"]].copy()
    fraud["flagged"] = fraud["risk_tier"].isin(FLAG_FOR_REVIEW_TIERS)
    detection = fraud.groupby("fraud_type")["flagged"].mean().sort_values().reset_index()
    detection.columns = ["fraud_type", "detection_rate"]
    fig = px.bar(
        detection,
        x="detection_rate",
        y="fraud_type",
        orientation="h",
        text=detection["detection_rate"].map(lambda v: f"{v:.0%}"),
        color_discrete_sequence=[CATEGORICAL[3]],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        title="Detection rate by fraud type (synthetic ground truth)",
        xaxis_tickformat=".0%",
        xaxis_title="Detection rate",
        yaxis_title=None,
        xaxis_range=[0, 1.1],
    )
    return fig


if __name__ == "__main__":
    main()
