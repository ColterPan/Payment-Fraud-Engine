# Payment Fraud Engine

A rule-based Accounts Payable (AP) fraud-detection engine, a 20,000-row
synthetic AP transaction dataset with labeled fraud patterns, and a Streamlit
dashboard that shows the data before and after scoring.

This is an educational / portfolio project, **not** a production fraud or
compliance tool. All data is synthetic (Faker, fixed seed) — no real
vendors, employees, or transactions.

## Screenshots

| Before — raw AP log                            | After — scored & flagged                     |
| ----------------------------------------------- | --------------------------------------------- |
| ![Before tab](docs/images/dashboard_before.png) | ![After tab](docs/images/dashboard_after.png) |

| Detection accuracy vs. synthetic ground truth       |
| --------------------------------------------------- |
| ![Accuracy tab](docs/images/dashboard_accuracy.png) |

## Why rule-based, not ML

A black-box classifier needs labeled training data and gives a reviewer no
"why was this flagged" explanation — the opposite of what an AP reviewer
needs. This engine instead runs a fixed set of plain-English rules (duplicate
invoices, vendor bank-account changes right before a large payment,
segregation-of-duties violations, etc.), each contributing a weight to a
0–100 risk score. Every flagged transaction comes with the specific reasons
it was flagged. See [`docs/fraud_rules_catalog.md`](docs/fraud_rules_catalog.md)
for the full rule list, weights, and rationale.

To make the engine's effectiveness measurable rather than just plausible, the
synthetic data generator keeps a ground-truth label on every row
(`is_fraud_actual`, `fraud_type`). The rule engine **never reads these
columns** — enforced by a test (`tests/test_pipeline.py`) that tampers with
the labels and asserts the risk scores don't change. The dashboard's
"Detection Accuracy" tab is the only place ground truth is used, to report
precision/recall — something only possible because this is a demo dataset
with known answers.

On the current generated dataset (20,000 transactions, ~4.5% labeled fraud):

- **Precision ~93%** — of everything flagged High/Critical, ~93% is actually
  fraud.
- **Recall ~88%** — the engine catches ~88% of the injected fraud.

Exact numbers vary slightly by dataset seed/size; run
`python scripts/run_pipeline.py` to see the numbers for your own generated
data.

## Architecture

```mermaid
flowchart LR
    A[generate_ap_data.py<br/>Faker, fixed seed] --> B[data/raw/ap_transactions.csv]
    A --> C[data/raw/employee_master.csv]
    B --> D[engine/scoring.py<br/>runs every rule]
    C --> D
    D --> E[data/processed/ap_transactions_scored.csv]
    D --> F[data/processed/flagged_for_review.csv]
    E --> G[Streamlit dashboard<br/>app/dashboard.py]
    F --> G
```

- **`src/data_generation/`** — builds the synthetic vendor master, employee
  master, and the AP transaction log itself, injecting ~10 distinct fraud
  patterns at a realistic ~4.5% rate.
- **`src/engine/`** — `rules.py` (independently testable rule functions),
  `scoring.py` (aggregates rule results into a risk score/tier), `pipeline.py`
  (orchestrates read → score → write).
- **`app/dashboard.py`** — Streamlit viewer: raw data before scoring, scored
  data with flagged transactions and reasons after scoring, and a detection
  accuracy panel.

## Install

Requires Python 3.11+.

```bash
git clone <this-repo-url>
cd payment-fraud-engine
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\activate.bat on cmd, or .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

## Usage

Generate synthetic data and run the fraud-detection pipeline:

```bash
python scripts/run_pipeline.py               # uses existing data/raw CSVs if present
python scripts/run_pipeline.py --regenerate   # forces a fresh synthetic dataset
```

This prints a summary (transactions flagged, dollar amount at risk,
precision/recall vs. ground truth) and writes:

- `data/processed/ap_transactions_scored.csv` — every transaction with its
  risk score, tier, triggered rules, and reasons.
- `data/processed/flagged_for_review.csv` — just the High/Critical subset.

Launch the dashboard:

```bash
streamlit run app/dashboard.py
```

Then open the URL Streamlit prints (defaults to http://localhost:8501). The
sidebar has a "Regenerate synthetic data" button to generate a fresh dataset
from the UI.

## Project structure

```
payment-fraud-engine/
├── src/
│   ├── data_generation/     synthetic vendor/employee/transaction generation
│   └── engine/               rules, scoring, pipeline orchestration
├── app/dashboard.py           Streamlit before/after viewer
├── scripts/run_pipeline.py    CLI entry point
├── data/
│   ├── raw/                   generated "before" data (committed sample)
│   └── processed/             scored "after" output (committed sample)
├── tests/                     pytest unit + integration tests
├── docs/fraud_rules_catalog.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Testing

```bash
pytest
```

Covers: data generator schema/determinism, one positive + one negative case
per rule, and pipeline-level checks (output schema, that scoring ignores
ground truth, that flagged transactions skew toward actual fraud).

## Data safety

Every name, vendor, address, tax ID, and bank detail is generated by
[Faker](https://faker.readthedocs.io/) under a fixed seed — fully synthetic
and reproducible. The generator and engine run entirely offline: no API
keys, no credentials, no network calls anywhere in this project.

## Known limitations

- Rule thresholds and weights (e.g. the $10,000 approval threshold) are
  illustrative starting points for a demo, not compliance-grade cutoffs
  tuned against real loss data.
- Some signals (a missing PO, an off-hours submission) are intentionally
  weak alone and only push a transaction into the flagged tier when combined
  with other signals — see `docs/fraud_rules_catalog.md` for the full
  rationale per rule.
- Thresholds are global rather than tuned per department or vendor category.

## License

[MIT](LICENSE)
