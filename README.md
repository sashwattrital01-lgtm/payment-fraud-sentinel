# Real-Time Payment Fraud & Velocity Sentinel

Production-oriented FinTech and quantitative finance application for real-time payment fraud risk scoring and cost-optimal decision thresholds.

## Architecture

```mermaid
flowchart LR
    Raw[Raw payment events CSV/Parquet] --> Ingest[Ingestion: validate, dedupe, cache]
    Ingest --> EDA[Statistical EDA: class balance, velocity, missingness]
    EDA --> Train[ML Engine: LightGBM + isotonic calibration]
    Train --> Artifact[Serialized model artifact + run ID]
    Artifact --> API[FastAPI Decimal API]
    API --> Score[POST /v1/score]
    API --> Loss[POST /v1/expected-loss]
    API --> Report[GET /v1/report.csv | /v1/report.pdf]
    API --> UI[Interactive dashboard: threshold & cost sliders]
```

## UI / Dashboard Preview

![Payment Fraud & Velocity Sentinel Dashboard](docs/assets/dashboard-preview.svg)

The interactive dashboard (`web/index.html`) connects to the FastAPI service at `http://localhost:8000` and provides:

- **KPI cards** with tabular-nums monospace formatting for all currency/percentage figures
- **Decision threshold & cost sliders** with live expected-loss recomputation
- **Top risk transactions table** with color-coded risk badges (high/med/low)
- **CSV and PDF export** tied to the active run ID
- **Dark/light mode support** with high-contrast institutional styling

## Financial Math Policy
All currency values use exact `Decimal` and integer minor units (cents) end-to-end. No unrounded floating-point arithmetic is used for balances, losses, fees, or expected credit calculations.

## Quick Start

```powershell
# 1. Install Python dependencies
pip install fastapi uvicorn pandas scikit-learn joblib pyarrow reportlab
pip install lightgbm  # optional; falls back to logistic regression

# 2. Stage a transaction CSV (see tests/fixtures/sample_transactions.csv schema)
#    Place it at data/raw/sample_transactions.csv

# 3. Start the API
uvicorn payment_fraud_sentinel.service.api:app --reload

# 4. Train a model
curl -X POST http://localhost:8000/v1/train \
  -H "Content-Type: application/json" \
  -d '{"source":"data/raw/sample_transactions.csv","label_column":"is_fraud","transform_version":"v1"}'

# 5. Score a transaction
curl -X POST http://localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -d '{"event_id":"e1","event_ts_utc":"2024-01-01T00:00:00Z","amount_cents":1000,"merchant_id":"m1","device_id":"d1","customer_id":"c1","channel":"online","country":"US","mcc":"5411","velocity_60m":0}'

# 6. Compute expected loss
curl -X POST http://localhost:8000/v1/expected-loss \
  -H "Content-Type: application/json" \
  -d '{"total_tx":100000,"fraud_rate":"0.0025","recall":"0.78","fpr":"0.0045","fn_cost_cents":14000,"fp_cost_cents":1200}'

# 7. Open the dashboard
#    web/index.html (connects to http://localhost:8000)
```

## Run Tests

```powershell
pip install pytest
python -m pytest tests/ -v
```

## Repository Contents

| Path | Purpose |
|------|---------|
| `src/payment_fraud_sentinel/ingestion.py` | Schema validation, dedupe, atomic Parquet cache, retry/backoff |
| `src/payment_fraud_sentinel/eda.py` | Class balance, amount distributions, merchant/device risk, velocity |
| `src/payment_fraud_sentinel/engine.py` | LightGBM/logistic training, scoring, PR-AUC/ROC-AUC, expected loss |
| `src/payment_fraud_sentinel/service/api.py` | FastAPI catalog, train, run, score, expected-loss, CSV/PDF reports |
| `src/payment_fraud_sentinel/service/engine.py` | Decimal cents/dollars conversion helpers |
| `tests/test_full.py` | Unit + API tests for ingestion, EDA, engine, and service |
| `web/index.html` | Interactive dashboard: KPI cards, threshold/cost sliders, risk table, CSV/PDF export |
| `docs/methodology.md` | Methodology, cost model, guardrails, disclaimers |

## Repository Structure

```
payment-fraud-sentinel/
  CONTEXT.md                 responsibilities, contracts, published URL
  ARCHITECTURE.md            Mermaid data-flow diagram
  README.md                  setup, quick start, tests, structure
  .gitignore                 excludes caches, env, node_modules, pycache
  src/payment_fraud_sentinel/
    ingestion.py
    eda.py
    engine.py
    service/api.py
    service/engine.py
  tests/test_full.py
  web/index.html
  docs/methodology.md
  artifacts/                 serialized model artifacts (excluded from Git)
  data/cache/                versioned Parquet cache (excluded from Git)
  .github/workflows/ci.yml   CI test workflow
```

## Disclaimer
Model outputs, stress scenarios, threshold recommendations, and expected-loss figures are analytical demonstrations only and do not constitute investment, credit, fraud-prevention, or legal advice. Use at your own risk.

## Repository
https://github.com/sashwattrital01-lgtm/payment-fraud-sentinel
