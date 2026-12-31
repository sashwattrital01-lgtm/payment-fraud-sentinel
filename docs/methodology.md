# Methodology — Payment Fraud & Velocity Sentinel

## Objective
Score card and transfer payment events for fraud risk using rolling velocity features, merchant/device risk signals, and cost-weighted decision thresholds that minimize expected net loss from fraud chargebacks and false-positive declines.

## Data
- One observation = one payment event keyed by `event_id` with timestamp, amount (cents), merchant, device, customer, channel, country, MCC, and optional `is_fraud` label.
- Ingestion validates schema, deduplicates by `event_id`, drops rows missing keys/timestamps/amounts, and writes an atomic Parquet cache keyed by raw SHA-256 digest + transform version.
- Bounded retries with linear backoff on transient failures.

## Features
- `amount_cents` (median-imputed, standard-scaled)
- `velocity_60m` = count of prior events by same `customer_id` within trailing 60 minutes
- `channel`, `country`, `mcc` (one-hot encoded, unknown categories ignored)

## Model
- LightGBM classifier with `class_weight="balanced"` when available; calibrated with isotonic regression (3-fold CV).
- Falls back to `LogisticRegression` with `class_weight="balanced"` if LightGBM is unavailable.
- Chronological train/validation split; no future leakage.
- Decision threshold chosen to maximize F1 subject to recall >= 0.70 when possible.

## Metrics
- PR-AUC, ROC-AUC, recall@K (top 50/100/200/500 by score)
- Expected net loss = missed_fraud × FN_cost + false_positives × FP_cost, computed in exact integer cents.

## Cost Model (defaults)
- False negative (missed fraud): 1,400.00 USD (140,000 cents)
- False positive (false decline / review friction): 12.00 USD (1,200 cents)
- Threshold slider and cost inputs drive live expected-loss recomputation via `/v1/expected-loss`.

## Guardrails & Disclaimers
- Monetary math uses `Decimal` and integer minor units (cents) end-to-end; no float currency math.
- All outputs are analytical demonstrations, not financial, credit, or legal advice.
- No PII or customer identifiers are published. Raw caches live in `data/raw/` (excluded from Git).
- Model versions are pinned per run ID; re-training produces a new artifact and run record.
