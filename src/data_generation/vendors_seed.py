"""Reference data (vendor master, employee master) for the synthetic AP dataset.

Everything here is generated with Faker under a fixed seed, so it is
reproducible but entirely fictitious. No real companies or people are used.
"""

from __future__ import annotations

import random

import pandas as pd
from faker import Faker

# (category name, typical single-invoice amount range) — used as the baseline
# a vendor's invoices fluctuate around, and as the reference for the
# statistical-outlier rule.
CATEGORIES: list[tuple[str, tuple[float, float]]] = [
    ("Office Supplies", (50, 1200)),
    ("IT Services", (500, 15000)),
    ("Software Licensing", (200, 25000)),
    ("Consulting", (2000, 60000)),
    ("Utilities", (300, 8000)),
    ("Travel", (150, 6000)),
    ("Marketing", (500, 30000)),
    ("Facilities & Maintenance", (200, 12000)),
    ("Professional Services (Legal/Accounting)", (1000, 40000)),
    ("Logistics & Freight", (300, 20000)),
    ("Raw Materials", (1000, 50000)),
    ("Equipment Leasing", (500, 35000)),
]

DEPARTMENTS: list[str] = [
    "Finance",
    "Operations",
    "IT",
    "Marketing",
    "Sales",
    "Legal",
    "Human Resources",
    "Facilities",
    "Engineering",
    "Executive",
]

PAYMENT_METHODS: list[str] = ["ACH", "Check", "Wire"]

GL_ACCOUNT_BY_CATEGORY: dict[str, str] = {
    "Office Supplies": "6100 - Office Supplies",
    "IT Services": "6210 - IT Services",
    "Software Licensing": "6220 - Software & Subscriptions",
    "Consulting": "6300 - Consulting Fees",
    "Utilities": "6400 - Utilities",
    "Travel": "6500 - Travel & Entertainment",
    "Marketing": "6600 - Marketing & Advertising",
    "Facilities & Maintenance": "6700 - Facilities & Maintenance",
    "Professional Services (Legal/Accounting)": "6800 - Professional Services",
    "Logistics & Freight": "6900 - Logistics & Freight",
    "Raw Materials": "5100 - Cost of Goods Sold - Materials",
    "Equipment Leasing": "6250 - Equipment Leasing",
}


def build_vendor_master(n_vendors: int, seed: int) -> pd.DataFrame:
    """Build a synthetic vendor master list.

    Each vendor has a category-driven baseline amount (used both to generate
    realistic invoice amounts and, later, as the reference for the
    amount-outlier rule) and a bank-account-last-changed date, which fraud
    injection can move close to a payment date to simulate a BEC-style
    bank-detail swap.
    """
    fake = Faker()
    fake.seed_instance(seed)
    rng = random.Random(seed)

    vendors = []
    for i in range(n_vendors):
        category_name, (lo, hi) = CATEGORIES[i % len(CATEGORIES)]
        created_date = fake.date_between(start_date="-5y", end_date="-30d")
        vendors.append(
            {
                "vendor_id": f"VEND-{i + 1:04d}",
                "vendor_name": fake.company(),
                "vendor_category": category_name,
                "vendor_tax_id": f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}",
                "vendor_bank_account_last4": f"{rng.randint(0, 9999):04d}",
                "vendor_routing_number": f"{rng.randint(100000000, 999999999)}",
                "vendor_address": fake.address().replace("\n", ", "),
                "vendor_created_date": created_date,
                "vendor_bank_last_changed_date": created_date,
                "baseline_amount_low": lo,
                "baseline_amount_high": hi,
            }
        )
    return pd.DataFrame(vendors)


def build_employee_master(n_employees: int, seed: int) -> pd.DataFrame:
    """Build a synthetic employee master list (requesters/approvers)."""
    fake = Faker()
    fake.seed_instance(seed + 1)
    rng = random.Random(seed + 1)

    employees = []
    for i in range(n_employees):
        employees.append(
            {
                "employee_id": f"EMP-{i + 1:04d}",
                "employee_name": fake.name(),
                "department": rng.choice(DEPARTMENTS),
                "home_address": fake.address().replace("\n", ", "),
                "hire_date": fake.date_between(start_date="-8y", end_date="-30d"),
            }
        )
    return pd.DataFrame(employees)
