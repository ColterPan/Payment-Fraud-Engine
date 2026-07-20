"""Rule-based fraud detection checks for AP transactions.

Each rule is a small, independently testable function: given one transaction
row and a `RuleContext` of dataset-wide lookups (vendor statistics, known
employee addresses, duplicate/burst counts), it returns a `RuleResult` with a
plain-English reason. Rules never see the synthetic ground-truth columns —
`build_rule_context` and every rule function only ever receive a DataFrame
that already had them stripped (enforced in scoring.py and tested in
tests/test_pipeline.py).

Thresholds here are illustrative starting points for a demo, not
compliance-grade cutoffs — see docs/fraud_rules_catalog.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

APPROVAL_THRESHOLD = 10_000.0
MIN_HISTORY_FOR_OUTLIER_CHECK = 3

GROUND_TRUTH_COLUMNS = {"is_fraud_actual", "fraud_type"}


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    triggered: bool
    reason: str
    weight: int


@dataclass(frozen=True)
class RuleContext:
    vendor_amount_mean: dict
    vendor_amount_std: dict
    vendor_txn_count: dict
    category_amount_mean: dict
    category_amount_std: dict
    invoice_number_counts: dict  # (vendor_id, invoice_number) -> count
    same_submitter_burst_counts: dict  # transaction_id -> same-vendor+same-submitter invoices within 3 days
    structuring_sibling_counts: dict  # transaction_id -> other near-threshold same-vendor invoices within 5 days
    employee_addresses: set


def build_rule_context(df: pd.DataFrame, employee_master: pd.DataFrame) -> RuleContext:
    """Precompute the dataset-wide aggregates rules need, once, instead of
    recomputing them per row."""
    vendor_amount_mean = df.groupby("vendor_id")["amount"].mean().to_dict()
    vendor_amount_std = df.groupby("vendor_id")["amount"].std(ddof=0).fillna(0).to_dict()
    vendor_txn_count = df.groupby("vendor_id")["amount"].count().to_dict()

    category_amount_mean = df.groupby("vendor_category")["amount"].mean().to_dict()
    category_amount_std = df.groupby("vendor_category")["amount"].std(ddof=0).fillna(0).to_dict()

    invoice_number_counts = df.groupby(["vendor_id", "invoice_number"]).size().to_dict()

    same_submitter_burst_counts = _compute_same_submitter_burst_counts(df)
    structuring_sibling_counts = _compute_structuring_sibling_counts(df)

    employee_addresses = set(employee_master["home_address"].dropna())

    return RuleContext(
        vendor_amount_mean=vendor_amount_mean,
        vendor_amount_std=vendor_amount_std,
        vendor_txn_count=vendor_txn_count,
        category_amount_mean=category_amount_mean,
        category_amount_std=category_amount_std,
        invoice_number_counts=invoice_number_counts,
        same_submitter_burst_counts=same_submitter_burst_counts,
        structuring_sibling_counts=structuring_sibling_counts,
        employee_addresses=employee_addresses,
    )


def _rolling_same_group_counts(df: pd.DataFrame, group_cols: list[str], window_days: int) -> dict:
    """For each transaction, how many other rows sharing `group_cols` fall
    within `window_days` of its invoice date. Shared helper for the burst and
    structuring-sibling checks below."""
    counts = {}
    dates = pd.to_datetime(df["invoice_date"])
    working = pd.DataFrame({"transaction_id": df["transaction_id"], "invoice_date": dates, **{c: df[c] for c in group_cols}})
    window = pd.Timedelta(days=window_days)
    for _, group in working.groupby(group_cols):
        sorted_group = group.sort_values("invoice_date").reset_index(drop=True)
        invoice_dates = sorted_group["invoice_date"]
        txn_ids = sorted_group["transaction_id"]
        for i in range(len(sorted_group)):
            within_window = (invoice_dates - invoice_dates.iloc[i]).abs() <= window
            counts[txn_ids.iloc[i]] = int(within_window.sum())
    return counts


def _compute_same_submitter_burst_counts(df: pd.DataFrame) -> dict:
    """For each transaction, how many other invoices from the same vendor,
    submitted by the same person, landed within a 3-day window — a proxy for
    a fabricated-invoice burst. Restricting to the same submitter (rather
    than just the same vendor) is what separates this from a normal
    high-volume recurring vendor, where different people submit invoices
    over time."""
    return _rolling_same_group_counts(df, ["vendor_id", "submitted_by_id"], window_days=3)


def _compute_structuring_sibling_counts(df: pd.DataFrame) -> dict:
    """For each near-approval-threshold transaction, how many other
    near-threshold invoices from the same vendor landed within 5 days — the
    signature of splitting one large payment into several just-under-limit
    ones to dodge extra approval."""
    near_threshold = df[(df["amount"] >= APPROVAL_THRESHOLD * 0.9) & (df["amount"] < APPROVAL_THRESHOLD)]
    if near_threshold.empty:
        return {}
    return _rolling_same_group_counts(near_threshold, ["vendor_id"], window_days=5)


def rule_duplicate_invoice(row: pd.Series, ctx: RuleContext) -> RuleResult:
    key = (row["vendor_id"], row["invoice_number"])
    count = ctx.invoice_number_counts.get(key, 1)
    triggered = count > 1
    return RuleResult(
        "duplicate_invoice",
        triggered,
        f"Invoice number {row['invoice_number']} submitted {count} times for this vendor" if triggered else "",
        45,
    )


def rule_structuring_split_amount(row: pd.Series, ctx: RuleContext) -> RuleResult:
    is_near_threshold = APPROVAL_THRESHOLD * 0.9 <= row["amount"] < APPROVAL_THRESHOLD
    if not is_near_threshold:
        return RuleResult("structuring_split_amount", False, "", 15)

    sibling_count = ctx.structuring_sibling_counts.get(row["transaction_id"], 1) - 1
    if sibling_count >= 1:
        return RuleResult(
            "structuring_split_amount",
            True,
            f"{sibling_count + 1} near-threshold payments to this vendor within 5 days — possible structuring",
            45,
        )
    return RuleResult(
        "structuring_split_amount",
        True,
        f"Amount ${row['amount']:,.2f} is just under the ${APPROVAL_THRESHOLD:,.0f} approval threshold",
        15,
    )


def rule_new_vendor_large_payment(row: pd.Series, ctx: RuleContext) -> RuleResult:
    days_since_created = (pd.to_datetime(row["invoice_date"]) - pd.to_datetime(row["vendor_created_date"])).days
    category_mean = ctx.category_amount_mean.get(row["vendor_category"], 0)
    category_std = ctx.category_amount_std.get(row["vendor_category"], 0)
    is_new_vendor = 0 <= days_since_created <= 14
    is_large = row["amount"] > category_mean + 2 * category_std
    triggered = is_new_vendor and is_large
    return RuleResult(
        "new_vendor_large_payment",
        triggered,
        f"Vendor added {days_since_created} days before an unusually large ${row['amount']:,.2f} payment" if triggered else "",
        45,
    )


def rule_bank_account_recently_changed(row: pd.Series, ctx: RuleContext) -> RuleResult:
    days_since_change = (pd.to_datetime(row["invoice_date"]) - pd.to_datetime(row["vendor_bank_last_changed_date"])).days
    vendor_mean = ctx.vendor_amount_mean.get(row["vendor_id"], 0)
    triggered = 0 <= days_since_change <= 7 and row["amount"] > max(vendor_mean, 1)
    return RuleResult(
        "bank_account_recently_changed",
        triggered,
        f"Vendor bank details changed {days_since_change} days before a ${row['amount']:,.2f} payment" if triggered else "",
        55,
    )


def rule_segregation_of_duties(row: pd.Series, ctx: RuleContext) -> RuleResult:
    triggered = row["submitted_by_id"] == row["approved_by_id"]
    return RuleResult(
        "segregation_of_duties",
        triggered,
        f"{row['submitted_by']} both submitted and approved this payment" if triggered else "",
        45,
    )


def rule_sequential_invoice_burst(row: pd.Series, ctx: RuleContext) -> RuleResult:
    burst_count = ctx.same_submitter_burst_counts.get(row["transaction_id"], 1)
    triggered = burst_count >= 3
    return RuleResult(
        "sequential_invoice_burst",
        triggered,
        f"{burst_count} invoices from this vendor by the same submitter within a 3-day window" if triggered else "",
        45,
    )


def rule_missing_po_high_value(row: pd.Series, ctx: RuleContext) -> RuleResult:
    po_missing = pd.isna(row["po_number"]) or row["po_number"] in ("", None)
    triggered = po_missing and row["amount"] > 5_000
    return RuleResult(
        "missing_po_high_value",
        triggered,
        f"No purchase order on file for a ${row['amount']:,.2f} payment" if triggered else "",
        15,
    )


def rule_vendor_address_matches_employee(row: pd.Series, ctx: RuleContext) -> RuleResult:
    triggered = row["vendor_address"] in ctx.employee_addresses
    return RuleResult(
        "vendor_address_matches_employee",
        triggered,
        "Vendor address matches an employee's home address on file" if triggered else "",
        75,
    )


def rule_after_hours_submission(row: pd.Series, ctx: RuleContext) -> RuleResult:
    submitted = pd.to_datetime(row["submitted_date"])
    is_weekend = submitted.weekday() >= 5
    is_off_hours = submitted.hour < 6 or submitted.hour >= 22
    triggered = is_weekend or is_off_hours
    return RuleResult(
        "after_hours_submission",
        triggered,
        f"Submitted at an unusual time ({submitted.strftime('%A %H:%M')})" if triggered else "",
        15,
    )


def rule_amount_outlier_vs_vendor_history(row: pd.Series, ctx: RuleContext) -> RuleResult:
    vendor_id = row["vendor_id"]
    txn_count = ctx.vendor_txn_count.get(vendor_id, 0)
    mean = ctx.vendor_amount_mean.get(vendor_id, 0)
    std = ctx.vendor_amount_std.get(vendor_id, 0)
    if txn_count < MIN_HISTORY_FOR_OUTLIER_CHECK or std == 0:
        return RuleResult("amount_outlier_vs_vendor_history", False, "", 45)
    z_score = (row["amount"] - mean) / std
    triggered = z_score > 3
    return RuleResult(
        "amount_outlier_vs_vendor_history",
        triggered,
        f"Amount is a {z_score:.1f}-sigma outlier vs. this vendor's typical invoices" if triggered else "",
        45,
    )


ALL_RULES = [
    rule_duplicate_invoice,
    rule_structuring_split_amount,
    rule_new_vendor_large_payment,
    rule_bank_account_recently_changed,
    rule_segregation_of_duties,
    rule_sequential_invoice_burst,
    rule_missing_po_high_value,
    rule_vendor_address_matches_employee,
    rule_after_hours_submission,
    rule_amount_outlier_vs_vendor_history,
]
