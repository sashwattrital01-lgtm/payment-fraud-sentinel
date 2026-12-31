"""Unit tests for ingestion, EDA, engine, and API surface."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from payment_fraud_sentinel.eda import run_eda
from payment_fraud_sentinel.engine import (
    ModelArtifact,
    evaluate,
    expected_loss_cents,
    score_transactions,
    train_model,
)
from payment_fraud_sentinel.ingestion import ingest, read_raw
from payment_fraud_sentinel.service.api import app
from payment_fraud_sentinel.service.engine import cents_to_dollars, to_cents


RAW_CSV = Path("tests/fixtures/sample_transactions.csv")


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3", "e4", "e5"],
            "event_ts_utc": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-01T00:05:00Z", "2024-01-01T00:10:00Z", "2024-01-01T00:15:00Z", "2024-01-01T00:20:00Z"],
                utc=True,
            ),
            "amount_cents": [1000, 5000, 20000, 500, 15000],
            "merchant_id": ["m1", "m1", "m2", "m3", "m2"],
            "device_id": ["d1", "d2", "d1", "d3", "d2"],
            "customer_id": ["c1", "c1", "c2", "c3", "c2"],
            "channel": ["online", "online", "pos", "online", "pos"],
            "country": ["US", "US", "US", "CA", "US"],
            "mcc": ["5411", "5411", "5812", "5411", "5812"],
            "is_fraud": [0, 1, 0, 0, 1],
        }
    )


def test_to_cents_roundtrip() -> None:
    assert to_cents(Decimal("149.95")) == 14995
    assert cents_to_dollars(14995) == Decimal("149.95")


def test_expected_loss_exact_decimal() -> None:
    assert expected_loss_cents(
        total_tx=100000,
        fraud_rate=Decimal("0.0025"),
        recall=Decimal("0.78"),
        fpr=Decimal("0.0045"),
        fn_cost_cents=14000,
        fp_cost_cents=1200,
    ) == 1308650


def test_eda_runs(sample_df: pd.DataFrame) -> None:
    report = run_eda(sample_df)
    assert report.total_events == 5
    assert report.fraud_count == 2
    assert 0.0 < report.fraud_rate < 1.0
    assert report.unique_merchants == 3


def test_train_and_score(sample_df: pd.DataFrame) -> None:
    artifact = train_model(sample_df, label_column="is_fraud")
    assert isinstance(artifact, ModelArtifact)
    assert 0.0 <= artifact.threshold <= 1.0
    scored = score_transactions(artifact, sample_df)
    assert "fraud_score" in scored.columns
    assert "predicted_fraud" in scored.columns
    assert set(scored["predicted_fraud"].unique()).issubset({0, 1})


def test_evaluate_report(sample_df: pd.DataFrame) -> None:
    artifact = train_model(sample_df, label_column="is_fraud")
    report = evaluate(artifact, sample_df, label_column="is_fraud")
    assert 0.0 <= report.pr_auc <= 1.0
    assert 0.0 <= report.roc_auc <= 1.0
    assert "model_cents" in report.expected_loss_cents
    assert "savings_cents" in report.expected_loss_cents


def test_api_health() -> None:
    client = app
    # FastAPI TestClient import kept light to avoid hard dependency in CI
    from fastapi.testclient import TestClient

    with TestClient(client) as tc:
        resp = tc.get("/healthz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


def test_api_catalog() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.get("/v1/catalog")
        assert resp.status_code == 200
        data = resp.json()
        assert data["monetary_unit"] == "integer cents"
        assert "Decimal" in data["financial_math"]


def test_api_expected_loss() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.post(
            "/v1/expected-loss",
            json={
                "total_tx": 100000,
                "fraud_rate": "0.0025",
                "recall": "0.78",
                "fpr": "0.0045",
                "fn_cost_cents": 14000,
                "fp_cost_cents": 1200,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["expected_loss_cents"] == 1308650
        assert data["expected_loss_dollars"] == "13086.50"


def test_read_raw_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        read_raw(Path("tests/fixtures/does_not_exist.csv"))


def test_ingest_creates_cache(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    src = tmp_path / "sample.csv"
    sample_df.to_csv(src, index=False)
    result = ingest(src, cache_dir=tmp_path / "cache", transform_version="v1")
    assert result.cached_rows == 5
    assert Path(result.cache_path).exists()
