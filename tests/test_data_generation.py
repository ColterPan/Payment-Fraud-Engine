import pandas as pd
import pytest

from src.data_generation.generate_ap_data import FRAUD_TYPES, generate_ap_transactions

REQUIRED_NON_NULL_COLUMNS = [
    "transaction_id",
    "invoice_number",
    "vendor_id",
    "vendor_name",
    "invoice_date",
    "amount",
    "submitted_by",
    "approved_by",
    "is_fraud_actual",
]


@pytest.fixture(scope="module")
def small_dataset() -> pd.DataFrame:
    return generate_ap_transactions(total_rows=800, fraud_rate=0.05, seed=7).transactions


def test_generates_at_least_the_requested_row_count(small_dataset: pd.DataFrame) -> None:
    # Some fraud patterns emit multiple related rows per event, so the
    # actual count can be slightly above the target but never below it.
    assert len(small_dataset) >= 800


def test_transaction_ids_are_unique(small_dataset: pd.DataFrame) -> None:
    assert small_dataset["transaction_id"].is_unique


def test_required_columns_have_no_nulls(small_dataset: pd.DataFrame) -> None:
    for column in REQUIRED_NON_NULL_COLUMNS:
        assert small_dataset[column].notna().all(), f"{column} has null values"


def test_fraud_rate_is_close_to_target(small_dataset: pd.DataFrame) -> None:
    fraud_rate = small_dataset["is_fraud_actual"].mean()
    assert 0.03 <= fraud_rate <= 0.10


def test_fraud_rows_have_a_known_fraud_type(small_dataset: pd.DataFrame) -> None:
    fraud_rows = small_dataset[small_dataset["is_fraud_actual"]]
    assert fraud_rows["fraud_type"].isin(FRAUD_TYPES).all()


def test_legit_rows_have_no_fraud_type(small_dataset: pd.DataFrame) -> None:
    legit_rows = small_dataset[~small_dataset["is_fraud_actual"]]
    assert legit_rows["fraud_type"].isna().all()


def test_generation_is_deterministic_given_the_same_seed() -> None:
    first = generate_ap_transactions(total_rows=200, seed=123)
    second = generate_ap_transactions(total_rows=200, seed=123)
    pd.testing.assert_frame_equal(first.transactions, second.transactions)
    pd.testing.assert_frame_equal(first.employees, second.employees)


def test_amounts_are_positive(small_dataset: pd.DataFrame) -> None:
    assert (small_dataset["amount"] > 0).all()
