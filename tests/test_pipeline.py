from pathlib import Path

import pandas as pd
import pytest

from src.data_generation.generate_ap_data import generate_ap_transactions
from src.engine.pipeline import run_pipeline
from src.engine.rules import GROUND_TRUTH_COLUMNS
from src.engine.scoring import score_transactions


@pytest.fixture(scope="module")
def generated():
    return generate_ap_transactions(total_rows=600, fraud_rate=0.05, seed=99)


@pytest.fixture(scope="module")
def small_dataset(generated) -> pd.DataFrame:
    return generated.transactions


@pytest.fixture(scope="module")
def employee_master(generated) -> pd.DataFrame:
    return generated.employees


def test_scored_output_has_expected_risk_columns(small_dataset, employee_master):
    scored = score_transactions(small_dataset, employee_master)
    for column in ["risk_score", "risk_tier", "triggered_rules", "flag_reasons"]:
        assert column in scored.columns
    assert scored["risk_score"].between(0, 100).all()
    assert scored["risk_tier"].isin(["Low", "Medium", "High", "Critical"]).all()


def test_scoring_does_not_use_ground_truth_labels(small_dataset, employee_master):
    """The rule engine must produce the same scores regardless of the
    synthetic answer key — otherwise it would be cheating."""
    scored_original = score_transactions(small_dataset, employee_master)

    tampered = small_dataset.copy()
    tampered["is_fraud_actual"] = ~tampered["is_fraud_actual"]
    tampered["fraud_type"] = "some_other_label"
    scored_tampered = score_transactions(tampered, employee_master)

    pd.testing.assert_series_equal(scored_original["risk_score"], scored_tampered["risk_score"])


def test_flagged_transactions_skew_toward_actual_fraud(small_dataset, employee_master):
    scored = score_transactions(small_dataset, employee_master)
    flagged = scored[scored["risk_tier"].isin(["High", "Critical"])]
    overall_fraud_rate = scored["is_fraud_actual"].mean()
    flagged_fraud_rate = flagged["is_fraud_actual"].mean() if len(flagged) else 0.0
    assert flagged_fraud_rate > overall_fraud_rate


def test_run_pipeline_end_to_end(tmp_path: Path, small_dataset, employee_master):
    raw_path = tmp_path / "ap_transactions.csv"
    employee_path = tmp_path / "employee_master.csv"
    scored_path = tmp_path / "scored.csv"
    flagged_path = tmp_path / "flagged.csv"

    small_dataset.to_csv(raw_path, index=False)
    employee_master.to_csv(employee_path, index=False)

    summary = run_pipeline(
        raw_path=raw_path,
        employee_master_path=employee_path,
        scored_output_path=scored_path,
        flagged_output_path=flagged_path,
    )

    assert scored_path.exists()
    assert flagged_path.exists()
    assert summary.total_transactions == len(small_dataset)
    assert 0 <= summary.flagged_count <= summary.total_transactions
    assert summary.precision is not None and 0.0 <= summary.precision <= 1.0
    assert summary.recall is not None and 0.0 <= summary.recall <= 1.0
