# Architecture — payment-fraud-sentinel

```mermaid
flowchart LR
    Raw[Raw payment events CSV/Parquet] --> Ingest[Ingestion: validate schema, dedupe by event_id, atomic Parquet cache]
    Ingest --> EDA[Statistical EDA: class balance, amount distribution, merchant/device risk, velocity_60m]
    EDA --> Train[ML Engine: LightGBM + isotonic calibration; logistic regression fallback]
    Train --> Artifact[Serialized model artifact + deterministic run ID]
    Artifact --> API[FastAPI Decimal API: /v1/catalog, /v1/train, /v1/runs/{id}, /v1/score, /v1/expected-loss, /v1/report.csv, /v1/report.pdf]
    API --> UI[Interactive dashboard: threshold & cost sliders, KPI cards, risk table, CSV/PDF export]
    API --> Loss[Expected loss in exact integer cents: missed_fraud × FN_cost + FP × FP_cost]
```

**Financial math policy:** `Decimal` and integer minor units (cents) end-to-end; no unrounded float currency math.
