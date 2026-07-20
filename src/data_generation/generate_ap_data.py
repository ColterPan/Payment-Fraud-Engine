"""Synthetic Accounts Payable (AP) transaction log generator.

Produces a mostly-legitimate AP transaction log (recurring vendors, normal
approval patterns, typical amounts) with a small, labeled percentage of
injected fraud patterns layered on top. Everything is generated with Faker
under a fixed seed — fully synthetic, reproducible, and safe to publish.

Ground-truth columns (`is_fraud_actual`, `fraud_type`) are included so the
rule engine's effectiveness can be measured, but the engine itself must never
read them — see src/engine/scoring.py, which explicitly drops them before
scoring.

Run directly to (re)generate data/raw/ap_transactions.csv:
    python -m src.data_generation.generate_ap_data
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
from faker import Faker

from src.data_generation.vendors_seed import (
    DEPARTMENTS,
    GL_ACCOUNT_BY_CATEGORY,
    PAYMENT_METHODS,
    build_employee_master,
    build_vendor_master,
)

SEED = 42
TOTAL_ROWS = 20_000
FRAUD_RATE = 0.045  # ~4.5% of rows belong to an injected fraud pattern
N_VENDORS = 400
N_EMPLOYEES = 150
APPROVAL_THRESHOLD = 10_000.0  # payments at/above this need extra sign-off

DATA_WINDOW_START = date.today() - timedelta(days=730)
DATA_WINDOW_END = date.today() - timedelta(days=1)

FRAUD_TYPES = [
    "duplicate_invoice",
    "structuring_split_amount",
    "new_vendor_large_first_payment",
    "bank_account_change_before_payment",
    "segregation_of_duties_violation",
    "sequential_fabricated_invoices",
    "missing_po_high_value",
    "vendor_address_matches_employee",
    "after_hours_submission",
    "amount_outlier_vs_vendor_history",
]

OUTPUT_PATH = Path("data/raw/ap_transactions.csv")
EMPLOYEE_MASTER_PATH = Path("data/raw/employee_master.csv")


class _IdSequence:
    """Simple incrementing counter, one sequence per vendor (invoice numbers)
    and one global sequence (transaction ids)."""

    def __init__(self) -> None:
        self._per_vendor: dict[str, int] = defaultdict(int)

    def next_invoice_number(self, vendor_id: str) -> str:
        self._per_vendor[vendor_id] += 1
        return f"{vendor_id}-{self._per_vendor[vendor_id]:05d}"


def _business_datetime(rng: random.Random, day: date, off_hours: bool = False) -> datetime:
    """Combine a date with a plausible time. Normal business hours by
    default; `off_hours` produces a late-night timestamp for the
    after-hours-submission fraud pattern."""
    if off_hours:
        hour = rng.choice([0, 1, 2, 3, 4, 22, 23])
    else:
        hour = rng.randint(8, 18)
    minute = rng.randint(0, 59)
    return datetime.combine(day, time(hour=hour, minute=minute))


def _random_business_day(rng: random.Random, start: date, end: date, weekend_ok: bool = False) -> date:
    span = (end - start).days
    for _ in range(30):  # bounded retries; falls through to whatever it lands on
        candidate = start + timedelta(days=rng.randint(0, max(span, 0)))
        if weekend_ok or candidate.weekday() < 5:
            return candidate
    return candidate


def _random_amount(rng: random.Random, low: float, high: float) -> float:
    # Skewed toward the lower end of the vendor's range, like real invoice mixes.
    amount = low + (high - low) * (rng.random() ** 2)
    return round(amount, 2)


def _pick_vendor(rng: random.Random, vendors: pd.DataFrame, weights: list[float]) -> pd.Series:
    return vendors.iloc[rng.choices(range(len(vendors)), weights=weights, k=1)[0]]


def _pick_employee(rng: random.Random, employees: pd.DataFrame, department: str | None = None) -> pd.Series:
    pool = employees[employees["department"] == department] if department else employees
    if pool.empty:
        pool = employees
    return pool.iloc[rng.randrange(len(pool))]


def _base_row(
    rng: random.Random,
    vendor: pd.Series,
    employees: pd.DataFrame,
    ids: _IdSequence,
    invoice_date: date | None = None,
) -> dict:
    """A normal-looking transaction for the given vendor. Callers mutate the
    result to build specific fraud scenarios."""
    invoice_date = invoice_date or _random_business_day(rng, DATA_WINDOW_START, DATA_WINDOW_END)
    due_date = invoice_date + timedelta(days=rng.choice([15, 30, 30, 45, 60]))
    submitted_date = _business_datetime(rng, invoice_date + timedelta(days=rng.randint(0, 3)))
    requester = _pick_employee(rng, employees)
    approver = _pick_employee(rng, employees, department=requester["department"])
    # Approvers shouldn't be the same person as the requester in normal flow.
    tries = 0
    while approver["employee_id"] == requester["employee_id"] and tries < 5:
        approver = _pick_employee(rng, employees, department=requester["department"])
        tries += 1
    approved_date = submitted_date + timedelta(hours=rng.randint(2, 96))

    amount = _random_amount(rng, vendor["baseline_amount_low"], vendor["baseline_amount_high"])
    category = vendor["vendor_category"]

    return {
        "invoice_number": ids.next_invoice_number(vendor["vendor_id"]),
        "vendor_id": vendor["vendor_id"],
        "vendor_name": vendor["vendor_name"],
        "vendor_category": category,
        "vendor_tax_id": vendor["vendor_tax_id"],
        "vendor_bank_account_last4": vendor["vendor_bank_account_last4"],
        "vendor_routing_number": vendor["vendor_routing_number"],
        "vendor_address": vendor["vendor_address"],
        "vendor_created_date": vendor["vendor_created_date"],
        "vendor_bank_last_changed_date": vendor["vendor_bank_last_changed_date"],
        "invoice_date": invoice_date,
        "due_date": due_date,
        "submitted_date": submitted_date,
        "submitted_by_id": requester["employee_id"],
        "submitted_by": requester["employee_name"],
        "department": requester["department"],
        "approved_by_id": approver["employee_id"],
        "approved_by": approver["employee_name"],
        "approved_date": approved_date,
        "gl_account": GL_ACCOUNT_BY_CATEGORY[category],
        "amount": amount,
        "currency": "USD",
        "payment_method": rng.choices(PAYMENT_METHODS, weights=[0.7, 0.2, 0.1])[0],
        "payment_status": rng.choices(["Paid", "Pending", "Rejected"], weights=[0.85, 0.12, 0.03])[0],
        "po_number": f"PO-{rng.randint(100000, 999999)}" if rng.random() > 0.08 else None,
        "description": f"{category} services/goods from {vendor['vendor_name']}",
        "is_fraud_actual": False,
        "fraud_type": None,
    }


# --------------------------------------------------------------------------
# Fraud pattern generators — each returns a list of one or more row dicts,
# all sharing the same fraud_type label.
# --------------------------------------------------------------------------


def _fraud_duplicate_invoice(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    original = _base_row(rng, vendor, employees, ids)
    duplicate = dict(original)
    # Reuse the same invoice number/amount but resubmit days later — the
    # hallmark of an accidental-or-deliberate duplicate payment.
    duplicate["submitted_date"] = original["submitted_date"] + timedelta(days=rng.randint(3, 14))
    duplicate["approved_date"] = duplicate["submitted_date"] + timedelta(hours=rng.randint(2, 48))
    duplicate["invoice_number"] = original["invoice_number"]
    for row in (original, duplicate):
        row["is_fraud_actual"] = True
        row["fraud_type"] = "duplicate_invoice"
    return [original, duplicate]


def _fraud_structuring_split_amount(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    invoice_date = _random_business_day(rng, DATA_WINDOW_START, DATA_WINDOW_END)
    rows = []
    for _ in range(2):
        row = _base_row(rng, vendor, employees, ids, invoice_date=invoice_date)
        row["amount"] = round(rng.uniform(APPROVAL_THRESHOLD * 0.92, APPROVAL_THRESHOLD * 0.999), 2)
        row["is_fraud_actual"] = True
        row["fraud_type"] = "structuring_split_amount"
        rows.append(row)
    return rows


def _fraud_new_vendor_large_first_payment(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors)).copy()
    invoice_date = _random_business_day(rng, DATA_WINDOW_START, DATA_WINDOW_END)
    vendor["vendor_created_date"] = invoice_date - timedelta(days=rng.randint(0, 10))
    vendor["vendor_bank_last_changed_date"] = vendor["vendor_created_date"]
    row = _base_row(rng, vendor, employees, ids, invoice_date=invoice_date)
    row["amount"] = round(vendor["baseline_amount_high"] * rng.uniform(2.0, 4.0), 2)
    row["po_number"] = None
    row["is_fraud_actual"] = True
    row["fraud_type"] = "new_vendor_large_first_payment"
    return [row]


def _fraud_bank_account_change_before_payment(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors)).copy()
    invoice_date = _random_business_day(rng, DATA_WINDOW_START, DATA_WINDOW_END)
    vendor["vendor_bank_last_changed_date"] = invoice_date - timedelta(days=rng.randint(1, 5))
    row = _base_row(rng, vendor, employees, ids, invoice_date=invoice_date)
    row["amount"] = round(vendor["baseline_amount_high"] * rng.uniform(1.2, 2.5), 2)
    row["is_fraud_actual"] = True
    row["fraud_type"] = "bank_account_change_before_payment"
    return [row]


def _fraud_segregation_of_duties(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    row = _base_row(rng, vendor, employees, ids)
    same_person = _pick_employee(rng, employees)
    row["submitted_by_id"] = row["approved_by_id"] = same_person["employee_id"]
    row["submitted_by"] = row["approved_by"] = same_person["employee_name"]
    row["department"] = same_person["department"]
    row["is_fraud_actual"] = True
    row["fraud_type"] = "segregation_of_duties_violation"
    return [row]


def _fraud_sequential_fabricated_invoices(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    start_day = _random_business_day(rng, DATA_WINDOW_START, DATA_WINDOW_END)
    same_submitter = _pick_employee(rng, employees)
    rows = []
    base_num = rng.randint(1000, 8000)
    for i in range(rng.randint(3, 5)):
        row = _base_row(rng, vendor, employees, ids, invoice_date=start_day + timedelta(days=i // 2))
        row["invoice_number"] = f"{vendor['vendor_id']}-SEQ-{base_num + i}"
        row["submitted_by_id"] = same_submitter["employee_id"]
        row["submitted_by"] = same_submitter["employee_name"]
        row["amount"] = round(vendor["baseline_amount_low"] * rng.uniform(1.0, 1.8), 2)
        row["is_fraud_actual"] = True
        row["fraud_type"] = "sequential_fabricated_invoices"
        rows.append(row)
    return rows


def _fraud_missing_po_high_value(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    row = _base_row(rng, vendor, employees, ids)
    row["po_number"] = None
    row["amount"] = round(max(vendor["baseline_amount_high"], 5000) * rng.uniform(1.1, 2.0), 2)
    row["is_fraud_actual"] = True
    row["fraud_type"] = "missing_po_high_value"
    return [row]


def _fraud_vendor_address_matches_employee(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors)).copy()
    conflicted_employee = _pick_employee(rng, employees)
    vendor["vendor_address"] = conflicted_employee["home_address"]
    row = _base_row(rng, vendor, employees, ids)
    row["submitted_by_id"] = conflicted_employee["employee_id"]
    row["submitted_by"] = conflicted_employee["employee_name"]
    row["department"] = conflicted_employee["department"]
    row["is_fraud_actual"] = True
    row["fraud_type"] = "vendor_address_matches_employee"
    return [row]


def _fraud_after_hours_submission(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    row = _base_row(rng, vendor, employees, ids)
    off_day = _random_business_day(rng, DATA_WINDOW_START, DATA_WINDOW_END, weekend_ok=True)
    row["submitted_date"] = _business_datetime(rng, off_day, off_hours=True)
    row["approved_date"] = row["submitted_date"] + timedelta(minutes=rng.randint(5, 90))
    row["is_fraud_actual"] = True
    row["fraud_type"] = "after_hours_submission"
    return [row]


def _fraud_amount_outlier(rng, vendors, employees, ids) -> list[dict]:
    vendor = _pick_vendor(rng, vendors, [1.0] * len(vendors))
    row = _base_row(rng, vendor, employees, ids)
    row["amount"] = round(vendor["baseline_amount_high"] * rng.uniform(6.0, 12.0), 2)
    row["is_fraud_actual"] = True
    row["fraud_type"] = "amount_outlier_vs_vendor_history"
    return [row]


_FRAUD_GENERATORS = {
    "duplicate_invoice": _fraud_duplicate_invoice,
    "structuring_split_amount": _fraud_structuring_split_amount,
    "new_vendor_large_first_payment": _fraud_new_vendor_large_first_payment,
    "bank_account_change_before_payment": _fraud_bank_account_change_before_payment,
    "segregation_of_duties_violation": _fraud_segregation_of_duties,
    "sequential_fabricated_invoices": _fraud_sequential_fabricated_invoices,
    "missing_po_high_value": _fraud_missing_po_high_value,
    "vendor_address_matches_employee": _fraud_vendor_address_matches_employee,
    "after_hours_submission": _fraud_after_hours_submission,
    "amount_outlier_vs_vendor_history": _fraud_amount_outlier,
}


@dataclass(frozen=True)
class GeneratedDataset:
    transactions: pd.DataFrame
    employees: pd.DataFrame


def generate_ap_transactions(
    total_rows: int = TOTAL_ROWS,
    fraud_rate: float = FRAUD_RATE,
    seed: int = SEED,
) -> GeneratedDataset:
    """Generate the synthetic AP transaction log and the employee master it
    was built against.

    Both must come from the same seed — the vendor-address-matches-employee
    fraud pattern plants a vendor address equal to a specific employee's home
    address, so scoring against a differently-seeded employee master would
    silently miss it. Returning them together keeps that pairing correct by
    construction instead of relying on callers to reconstruct a matching
    employee master themselves.
    """
    rng = random.Random(seed)
    vendors = build_vendor_master(N_VENDORS, seed)
    employees = build_employee_master(N_EMPLOYEES, seed)
    ids = _IdSequence()

    # A handful of vendors are heavy recurring relationships; most are used
    # occasionally — mirrors a realistic AP volume distribution.
    vendor_weights = [rng.uniform(1, 20) ** 2 for _ in range(len(vendors))]

    fraud_target = int(total_rows * fraud_rate)
    fraud_rows: list[dict] = []
    while len(fraud_rows) < fraud_target:
        fraud_type = rng.choice(FRAUD_TYPES)
        fraud_rows.extend(_FRAUD_GENERATORS[fraud_type](rng, vendors, employees, ids))

    legit_target = max(total_rows - len(fraud_rows), 0)
    legit_rows = [
        _base_row(rng, _pick_vendor(rng, vendors, vendor_weights), employees, ids) for _ in range(legit_target)
    ]

    all_rows = legit_rows + fraud_rows
    rng.shuffle(all_rows)

    df = pd.DataFrame(all_rows)
    df.insert(0, "transaction_id", [f"TXN-{i + 1:06d}" for i in range(len(df))])
    return GeneratedDataset(transactions=df, employees=employees)


def main() -> None:
    dataset = generate_ap_transactions()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.transactions.to_csv(OUTPUT_PATH, index=False)
    fraud_count = int(dataset.transactions["is_fraud_actual"].sum())
    total = len(dataset.transactions)
    print(f"Wrote {total:,} rows to {OUTPUT_PATH} ({fraud_count:,} labeled fraud, {fraud_count / total:.1%})")

    # Companion reference table: the vendor-address-matches-employee rule
    # cross-checks vendor addresses against this HR/employee master, the way
    # a real AP fraud check would join against HR data rather than trusting
    # anything on the transaction row itself.
    dataset.employees.to_csv(EMPLOYEE_MASTER_PATH, index=False)
    print(f"Wrote {len(dataset.employees):,} rows to {EMPLOYEE_MASTER_PATH}")


if __name__ == "__main__":
    main()
