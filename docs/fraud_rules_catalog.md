# Fraud Rules Catalog

The engine (`src/engine/rules.py`) runs every rule below against every
transaction. Each triggered rule contributes its **weight** to a 0–100 risk
score; a transaction's `risk_tier` is read off that score:

| Score range | Tier |
|---|---|
| 0–19 | Low |
| 20–44 | Medium |
| 45–69 | High |
| 70–100 | Critical |

Transactions at **High** or **Critical** are written to
`data/processed/flagged_for_review.csv`.

Weights are calibrated so that a handful of "smoking gun" signals reach High
or Critical on their own, while weaker, more circumstantial signals (a
missing PO, an odd submission time) only push a transaction there in
combination with something else. These thresholds are illustrative starting
points for a demo — a real deployment would tune them against its own loss
history and false-positive tolerance, ideally with finance/audit sign-off.

| Rule ID | Weight | What it checks | Why it's a red flag |
|---|---|---|---|
| `duplicate_invoice` | 45 | Same vendor + same invoice number appears more than once. | Classic accidental-or-deliberate double payment. |
| `structuring_split_amount` | 15 (45 if a same-vendor sibling near-threshold payment lands within 5 days) | Amount sits just under the approval threshold ($10,000 by default). | On its own, a lone near-threshold amount is common and weak evidence. Paired with a same-vendor sibling payment in the same window, it's the signature of deliberately splitting one large payment to dodge extra approval. |
| `new_vendor_large_payment` | 45 | Vendor was added to the vendor master within the last 14 days, and the payment is well above its category's typical amount. | Fraudsters often stand up a vendor and immediately push a large payment before anyone builds up a baseline for it. |
| `bank_account_recently_changed` | 55 | Vendor's on-file bank details changed within 7 days of a payment that's at or above the vendor's typical amount. | The hallmark of business-email-compromise (BEC) fraud: divert a legitimate vendor's payment by swapping the bank account just before it's due. |
| `segregation_of_duties` | 45 | The same person both submitted and approved the payment. | A basic internal-control failure — no independent second set of eyes on the payment. |
| `sequential_invoice_burst` | 45 | 3+ invoices from the same vendor, submitted by the same person, within a 3-day window. | Consistent with fabricated invoices being pushed through quickly by one person, rather than the normal cadence of a real vendor relationship. Restricting to the *same submitter* (not just the same vendor) is what separates this from an ordinary high-volume recurring vendor, where different people submit invoices over time. |
| `missing_po_high_value` | 15 | No purchase order on file for a payment over $5,000. | Weak alone (PO-less small purchases are normal), but a large payment with no PO skips a standard control and is worth a second look — especially combined with other signals. |
| `vendor_address_matches_employee` | 75 | Vendor's address matches an address in the employee master. | About as close to a smoking gun as AP fraud gets: a "vendor" that's actually an employee's home address, i.e. a shell company / conflict of interest. |
| `after_hours_submission` | 15 | Submitted on a weekend, or between 10pm–6am. | Weak alone — plenty of legitimate remote/flexible-hours activity happens off-hours — but corroborates other signals when it stacks with them. |
| `amount_outlier_vs_vendor_history` | 45 | Amount is a >3-sigma statistical outlier vs. that vendor's own transaction history (requires at least 3 prior transactions to establish a baseline). | A sudden payment far outside a vendor's normal range, even without any other red flag, deserves review. |

## Known limitations (by design, for a demo)

- **Rule-based, not ML.** Chosen deliberately for explainability — every flag
  comes with a plain-English reason. See the README's "Why rule-based, not
  ML" section.
- **Weak signals rarely trigger a flag alone.** `missing_po_high_value` and
  `after_hours_submission` are intentionally low-weight; they're meant to
  corroborate other signals rather than stand on their own. A transaction
  whose *only* problem is being submitted at 11pm on a Saturday will
  typically land in the Low or Medium tier, not High — that's a deliberate
  choice to keep the false-positive rate down, not a bug.
- **Thresholds are static and global** (e.g. one $10,000 approval threshold,
  one $5,000 PO threshold) rather than tuned per department or vendor
  category. A real deployment would want that granularity.
