import pandas as pd
import pytest

from src.engine.rules import (
    APPROVAL_THRESHOLD,
    RuleContext,
    rule_after_hours_submission,
    rule_amount_outlier_vs_vendor_history,
    rule_bank_account_recently_changed,
    rule_duplicate_invoice,
    rule_missing_po_high_value,
    rule_new_vendor_large_payment,
    rule_segregation_of_duties,
    rule_sequential_invoice_burst,
    rule_structuring_split_amount,
    rule_vendor_address_matches_employee,
)

DEFAULT_ROW = {
    "transaction_id": "TXN-000001",
    "vendor_id": "VEND-0001",
    "invoice_number": "VEND-0001-00001",
    "vendor_category": "Office Supplies",
    "vendor_address": "123 Normal St, Springfield, IL",
    "vendor_created_date": "2020-01-01",
    "vendor_bank_last_changed_date": "2020-01-01",
    "invoice_date": "2024-06-15",
    "submitted_date": "2024-06-15 10:00:00",  # a Saturday, used only when overridden
    "submitted_by_id": "EMP-0001",
    "submitted_by": "Alice Requester",
    "approved_by_id": "EMP-0002",
    "amount": 500.0,
    "po_number": "PO-123456",
}

DEFAULT_CONTEXT_KWARGS = dict(
    vendor_amount_mean={},
    vendor_amount_std={},
    vendor_txn_count={},
    category_amount_mean={},
    category_amount_std={},
    invoice_number_counts={},
    same_submitter_burst_counts={},
    structuring_sibling_counts={},
    employee_addresses=set(),
)


def make_row(**overrides) -> pd.Series:
    return pd.Series({**DEFAULT_ROW, **overrides})


def make_context(**overrides) -> RuleContext:
    return RuleContext(**{**DEFAULT_CONTEXT_KWARGS, **overrides})


def test_duplicate_invoice_flags_repeated_invoice_number():
    row = make_row()
    ctx = make_context(invoice_number_counts={("VEND-0001", "VEND-0001-00001"): 2})
    result = rule_duplicate_invoice(row, ctx)
    assert result.triggered


def test_duplicate_invoice_does_not_flag_unique_invoice_number():
    row = make_row()
    ctx = make_context(invoice_number_counts={("VEND-0001", "VEND-0001-00001"): 1})
    result = rule_duplicate_invoice(row, ctx)
    assert not result.triggered


def test_structuring_flags_amount_just_under_limit_even_without_a_sibling():
    row = make_row(amount=APPROVAL_THRESHOLD * 0.95)
    result = rule_structuring_split_amount(row, make_context())
    assert result.triggered


def test_structuring_does_not_flag_ordinary_amount():
    row = make_row(amount=500.0)
    result = rule_structuring_split_amount(row, make_context())
    assert not result.triggered


def test_structuring_weighs_a_split_payment_pair_more_heavily_than_a_lone_near_threshold_amount():
    row = make_row(amount=APPROVAL_THRESHOLD * 0.95)
    lone = rule_structuring_split_amount(row, make_context())

    ctx_with_sibling = make_context(structuring_sibling_counts={"TXN-000001": 2})
    paired = rule_structuring_split_amount(row, ctx_with_sibling)

    assert lone.triggered and paired.triggered
    assert paired.weight > lone.weight


def test_new_vendor_large_payment_flags_recent_vendor_with_outsized_amount():
    row = make_row(vendor_created_date="2024-06-10", invoice_date="2024-06-15", amount=10_000.0)
    ctx = make_context(category_amount_mean={"Office Supplies": 500}, category_amount_std={"Office Supplies": 100})
    result = rule_new_vendor_large_payment(row, ctx)
    assert result.triggered


def test_new_vendor_large_payment_does_not_flag_established_vendor():
    row = make_row(vendor_created_date="2018-01-01", invoice_date="2024-06-15", amount=10_000.0)
    ctx = make_context(category_amount_mean={"Office Supplies": 500}, category_amount_std={"Office Supplies": 100})
    result = rule_new_vendor_large_payment(row, ctx)
    assert not result.triggered


def test_bank_account_recently_changed_flags_change_shortly_before_large_payment():
    row = make_row(vendor_bank_last_changed_date="2024-06-12", invoice_date="2024-06-15", amount=5_000.0)
    ctx = make_context(vendor_amount_mean={"VEND-0001": 500.0})
    result = rule_bank_account_recently_changed(row, ctx)
    assert result.triggered


def test_bank_account_recently_changed_does_not_flag_old_change():
    row = make_row(vendor_bank_last_changed_date="2019-01-01", invoice_date="2024-06-15", amount=5_000.0)
    ctx = make_context(vendor_amount_mean={"VEND-0001": 500.0})
    result = rule_bank_account_recently_changed(row, ctx)
    assert not result.triggered


def test_segregation_of_duties_flags_same_requester_and_approver():
    row = make_row(submitted_by_id="EMP-0001", approved_by_id="EMP-0001")
    result = rule_segregation_of_duties(row, make_context())
    assert result.triggered


def test_segregation_of_duties_does_not_flag_different_people():
    row = make_row(submitted_by_id="EMP-0001", approved_by_id="EMP-0002")
    result = rule_segregation_of_duties(row, make_context())
    assert not result.triggered


def test_sequential_invoice_burst_flags_high_burst_count():
    row = make_row()
    ctx = make_context(same_submitter_burst_counts={"TXN-000001": 4})
    result = rule_sequential_invoice_burst(row, ctx)
    assert result.triggered


def test_sequential_invoice_burst_does_not_flag_isolated_invoice():
    row = make_row()
    ctx = make_context(same_submitter_burst_counts={"TXN-000001": 1})
    result = rule_sequential_invoice_burst(row, ctx)
    assert not result.triggered


def test_missing_po_flags_high_value_transaction_without_po():
    row = make_row(po_number=None, amount=8_000.0)
    result = rule_missing_po_high_value(row, make_context())
    assert result.triggered


def test_missing_po_does_not_flag_low_value_transaction_without_po():
    row = make_row(po_number=None, amount=200.0)
    result = rule_missing_po_high_value(row, make_context())
    assert not result.triggered


def test_vendor_address_matches_employee_flags_known_address():
    row = make_row(vendor_address="456 Employee Ave, Springfield, IL")
    ctx = make_context(employee_addresses={"456 Employee Ave, Springfield, IL"})
    result = rule_vendor_address_matches_employee(row, ctx)
    assert result.triggered


def test_vendor_address_matches_employee_does_not_flag_unrelated_address():
    row = make_row(vendor_address="789 Vendor Blvd, Springfield, IL")
    ctx = make_context(employee_addresses={"456 Employee Ave, Springfield, IL"})
    result = rule_vendor_address_matches_employee(row, ctx)
    assert not result.triggered


def test_after_hours_submission_flags_weekend_timestamp():
    row = make_row(submitted_date="2024-06-15 02:30:00")  # Saturday, 2:30am
    result = rule_after_hours_submission(row, make_context())
    assert result.triggered


def test_after_hours_submission_does_not_flag_normal_business_hours():
    row = make_row(submitted_date="2024-06-11 14:00:00")  # Tuesday, 2pm
    result = rule_after_hours_submission(row, make_context())
    assert not result.triggered


def test_amount_outlier_flags_far_above_vendor_average():
    row = make_row(amount=20_000.0)
    ctx = make_context(
        vendor_txn_count={"VEND-0001": 10},
        vendor_amount_mean={"VEND-0001": 1_000.0},
        vendor_amount_std={"VEND-0001": 200.0},
    )
    result = rule_amount_outlier_vs_vendor_history(row, ctx)
    assert result.triggered


def test_amount_outlier_does_not_flag_typical_amount():
    row = make_row(amount=1_050.0)
    ctx = make_context(
        vendor_txn_count={"VEND-0001": 10},
        vendor_amount_mean={"VEND-0001": 1_000.0},
        vendor_amount_std={"VEND-0001": 200.0},
    )
    result = rule_amount_outlier_vs_vendor_history(row, ctx)
    assert not result.triggered


def test_amount_outlier_skips_vendors_with_insufficient_history():
    row = make_row(amount=20_000.0)
    ctx = make_context(
        vendor_txn_count={"VEND-0001": 1},
        vendor_amount_mean={"VEND-0001": 1_000.0},
        vendor_amount_std={"VEND-0001": 0.0},
    )
    result = rule_amount_outlier_vs_vendor_history(row, ctx)
    assert not result.triggered
