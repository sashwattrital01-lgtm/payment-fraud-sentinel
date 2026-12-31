"""FastAPI service for payment-fraud-sentinel.

Exposes catalog metadata, transaction scoring, run management, expected-loss
computation, and CSV/PDF report generation. All monetary values use integer
cents (Decimal-backed) end-to-end.
"""

from __future__ import annotations

import io
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from payment_fraud_sentinel.eda import run_eda, summary_dict
from payment_fraud_sentinel.engine import (
    ModelArtifact,
    evaluate,
    expected_loss_cents,
    load_artifact,
    score_transactions,
    save_artifact,
    train_model,
)
from payment_fraud_sentinel.ingestion import ingest
from payment_fraud_sentinel.service.engine import cents_to_dollars, to_cents

app = FastAPI(title="Payment Fraud & Velocity Sentinel", version="0.1.0")

ARTIFACTS_DIR = Path("artifacts")
CACHE_DIR = Path("data/cache")
RUNS_DIR = Path("data/runs")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

_MODEL: ModelArtifact | None = None
_MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"


class CatalogResponse(BaseModel):
    name: str
    version: str
    monetary_unit: str
    financial_math: str
    endpoints: list[str]


class ScoreRequest(BaseModel):
    event_id: str
    event_ts_utc: str
    amount_cents: int
    merchant_id: str
    device_id: str
    customer_id: str
    channel: str
    country: str
    mcc: str
    velocity_60m: float = 0.0


class ScoreResponse(BaseModel):
    event_id: str
    fraud_score: float
    predicted_fraud: int
    threshold: float
    amount_cents: int
    amount_dollars: str


class TrainRequest(BaseModel):
    source: str = Field(..., description="Path to raw CSV/Parquet source")
    label_column: str = "is_fraud"
    transform_version: str = "v1"


class TrainResponse(BaseModel):
    run_id: str
    pr_auc: float
    roc_auc: float
    threshold: float
    total_events: int
    fraud_count: int
    artifact_path: str


class LossRequest(BaseModel):
    total_tx: int
    fraud_rate: str
    recall: str
    fpr: str
    fn_cost_cents: int
    fp_cost_cents: int


class LossResponse(BaseModel):
    expected_loss_cents: int
    expected_loss_dollars: str


class RunRecord(BaseModel):
    run_id: str
    created_at_utc: str
    source: str
    total_events: int
    fraud_count: int
    fraud_rate: str
    metrics: dict[str, Any]


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "model_loaded": "yes" if _MODEL is not None else "no"}


@app.get("/v1/catalog", response_model=CatalogResponse)
def catalog() -> CatalogResponse:
    return CatalogResponse(
        name="payment-fraud-sentinel",
        version="0.1.0",
        monetary_unit="integer cents",
        financial_math="Decimal / integer minor units only; no float currency math",
        endpoints=[
            "GET /healthz",
            "GET /v1/catalog",
            "POST /v1/train",
            "GET /v1/runs/{run_id}",
            "POST /v1/score",
            "POST /v1/expected-loss",
            "GET /v1/report.csv",
            "GET /v1/report.pdf",
        ],
    )


@app.post("/v1/train", response_model=TrainResponse)
def train(req: TrainRequest) -> TrainResponse:
    source = Path(req.source)
    if not source.exists():
        raise HTTPException(status_code=404, detail=f"Source not found: {source}")
    result = ingest(source, cache_dir=CACHE_DIR, transform_version=req.transform_version)
    df = pd.read_parquet(result.cache_path)
    eda = run_eda(df)
    artifact = train_model(df, label_column=req.label_column)
    run_id = str(uuid.uuid4())
    artifact_path = ARTIFACTS_DIR / f"fraud_model_{run_id}.joblib"
    save_artifact(artifact, artifact_path)
    global _MODEL
    _MODEL = artifact
    run_record = RunRecord(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source=str(source),
        total_events=eda.total_events,
        fraud_count=eda.fraud_count,
        fraud_rate=str(eda.fraud_rate),
        metrics=artifact.metrics,
    )
    (RUNS_DIR / f"{run_id}.json").write_text(json.dumps(asdict(run_record), indent=2))
    return TrainResponse(
        run_id=run_id,
        pr_auc=artifact.metrics["pr_auc"],
        roc_auc=artifact.metrics["roc_auc"],
        threshold=artifact.threshold,
        total_events=eda.total_events,
        fraud_count=eda.fraud_count,
        artifact_path=str(artifact_path),
    )


@app.get("/v1/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run_path = RUNS_DIR / f"{run_id}.json"
    if not run_path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return json.loads(run_path.read_text())


@app.post("/v1/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    global _MODEL
    if _MODEL is None:
        if _MODEL_PATH.exists():
            _MODEL = load_artifact(_MODEL_PATH)
        else:
            raise HTTPException(status_code=400, detail="No trained model available. Call POST /v1/train first.")
    row = {
        "event_id": req.event_id,
        "event_ts_utc": req.event_ts_utc,
        "amount_cents": req.amount_cents,
        "merchant_id": req.merchant_id,
        "device_id": req.device_id,
        "customer_id": req.customer_id,
        "channel": req.channel,
        "country": req.country,
        "mcc": req.mcc,
        "velocity_60m": req.velocity_60m,
    }
    df = pd.DataFrame([row])
    scored = score_transactions(_MODEL, df)
    score_row = scored.iloc[0]
    return ScoreResponse(
        event_id=req.event_id,
        fraud_score=float(score_row["fraud_score"]),
        predicted_fraud=int(score_row["predicted_fraud"]),
        threshold=_MODEL.threshold,
        amount_cents=req.amount_cents,
        amount_dollars=str(cents_to_dollars(Decimal(req.amount_cents))),
    )


@app.post("/v1/expected-loss", response_model=LossResponse)
def expected_loss(req: LossRequest) -> LossResponse:
    try:
        fraud_rate = Decimal(req.fraud_rate)
        recall = Decimal(req.recall)
        fpr = Decimal(req.fpr)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid decimal input: {exc}")
    cents = expected_loss_cents(
        total_tx=req.total_tx,
        fraud_rate=fraud_rate,
        recall=recall,
        fpr=fpr,
        fn_cost_cents=req.fn_cost_cents,
        fp_cost_cents=req.fp_cost_cents,
    )
    return LossResponse(expected_loss_cents=cents, expected_loss_dollars=str(cents_to_dollars(Decimal(cents))))


@app.get("/v1/report.csv")
def report_csv(run_id: str | None = Query(default=None)) -> StreamingResponse:
    run_path = RUNS_DIR / f"{run_id}.json" if run_id else None
    if run_id and not run_path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rows = []
    if run_id:
        record = json.loads(run_path.read_text())
        rows.append(
            {
                "run_id": record["run_id"],
                "created_at_utc": record["created_at_utc"],
                "source": record["source"],
                "total_events": record["total_events"],
                "fraud_count": record["fraud_count"],
                "fraud_rate": record["fraud_rate"],
                "pr_auc": record["metrics"].get("pr_auc"),
                "roc_auc": record["metrics"].get("roc_auc"),
                "threshold": record["metrics"].get("threshold"),
            }
        )
    else:
        for p in sorted(RUNS_DIR.glob("*.json")):
            record = json.loads(p.read_text())
            rows.append(
                {
                    "run_id": record["run_id"],
                    "created_at_utc": record["created_at_utc"],
                    "source": record["source"],
                    "total_events": record["total_events"],
                    "fraud_count": record["fraud_count"],
                    "fraud_rate": record["fraud_rate"],
                    "pr_auc": record["metrics"].get("pr_auc"),
                    "roc_auc": record["metrics"].get("roc_auc"),
                    "threshold": record["metrics"].get("threshold"),
                }
            )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="fraud_report.csv"'},
    )


@app.get("/v1/report.pdf")
def report_pdf(run_id: str | None = Query(default=None)) -> StreamingResponse:
    """Minimal PDF report generated with reportlab."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=501, detail=f"PDF generation unavailable: {exc}")
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle("Payment Fraud & Velocity Sentinel Report")
    c.drawString(72, 750, "Payment Fraud & Velocity Sentinel")
    c.drawString(72, 735, f"Generated: {datetime.now(timezone.utc).isoformat()}")
    c.drawString(72, 720, "Monetary unit: integer cents (Decimal-backed exact math)")
    y = 700
    if run_id:
        run_path = RUNS_DIR / f"{run_id}.json"
        if not run_path.exists():
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        record = json.loads(run_path.read_text())
        c.drawString(72, y, f"Run ID: {record['run_id']}")
        y -= 18
        c.drawString(72, y, f"Source: {record['source']}")
        y -= 18
        c.drawString(72, y, f"Total events: {record['total_events']}")
        y -= 18
        c.drawString(72, y, f"Fraud count: {record['fraud_count']}")
        y -= 18
        c.drawString(72, y, f"Fraud rate: {record['fraud_rate']}")
        y -= 18
        for key, val in record["metrics"].items():
            c.drawString(72, y, f"{key}: {val}")
            y -= 18
    else:
        c.drawString(72, y, "No run specified. Add ?run_id=<id> for a scoped report.")
    c.showPage()
    c.save()
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="fraud_report.pdf"'},
    )
