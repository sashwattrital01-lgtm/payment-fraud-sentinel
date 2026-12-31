"""Exploratory data analysis for payment-fraud-sentinel.

Computes class balance, amount distributions, velocity features, merchant and
device risk statistics, and missingness reports used to gate model training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class EDAReport:
    total_events: int
    fraud_count: int
    fraud_rate: float
    amount_mean_cents: float
    amount_median_cents: float
    amount_p99_cents: float
    missing_amount_pct: float
    missing_device_pct: float
    unique_merchants: int
    unique_devices: int
    top_merchants_by_fraud: list[dict[str, Any]]
    velocity_stats: dict[str, Any]


def load_cache(cache_path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(cache_path)


def compute_velocity(df: pd.DataFrame, window_minutes: int = 60) -> pd.DataFrame:
    df = df.sort_values("event_ts_utc")
    df = df.set_index("event_ts_utc")
    counts = (
        df.groupby("customer_id")["event_id"]
        .rolling(f"{window_minutes}min")
        .count()
        .reset_index(name=f"velocity_{window_minutes}m")
    )
    return df.reset_index().merge(counts, on=["customer_id", "event_ts_utc"], how="left")


def run_eda(df: pd.DataFrame) -> EDAReport:
    total = len(df)
    fraud_col = "is_fraud"
    fraud_count = int(df[fraud_col].sum()) if fraud_col in df.columns else 0
    fraud_rate = fraud_count / total if total else 0.0

    amounts = df["amount_cents"].dropna()
    missing_amount_pct = float(df["amount_cents"].isna().mean() * 100) if total else 0.0
    missing_device_pct = float(df["device_id"].isna().mean() * 100) if total else 0.0

    top_merchants = (
        df.groupby("merchant_id")[fraud_col]
        .agg(["sum", "count", "mean"])
        .sort_values("sum", ascending=False)
        .head(10)
        .reset_index()
    )
    top_merchants.columns = ["merchant_id", "fraud_count", "total_events", "fraud_rate"]
    top_merchants["fraud_rate"] = top_merchants["fraud_rate"].round(4)

    velocity = compute_velocity(df)
    velocity_col = "velocity_60m"
    velocity_stats = {
        "mean": float(velocity[velocity_col].mean()) if velocity_col in velocity.columns else 0.0,
        "p95": float(velocity[velocity_col].quantile(0.95)) if velocity_col in velocity.columns else 0.0,
        "max": float(velocity[velocity_col].max()) if velocity_col in velocity.columns else 0.0,
    }

    return EDAReport(
        total_events=total,
        fraud_count=fraud_count,
        fraud_rate=round(fraud_rate, 6),
        amount_mean_cents=round(float(amounts.mean()), 2) if len(amounts) else 0.0,
        amount_median_cents=round(float(amounts.median()), 2) if len(amounts) else 0.0,
        amount_p99_cents=round(float(amounts.quantile(0.99)), 2) if len(amounts) else 0.0,
        missing_amount_pct=round(missing_amount_pct, 4),
        missing_device_pct=round(missing_device_pct, 4),
        unique_merchants=int(df["merchant_id"].nunique()),
        unique_devices=int(df["device_id"].nunique()),
        top_merchants_by_fraud=top_merchants.to_dict(orient="records"),
        velocity_stats=velocity_stats,
    )


def summary_dict(report: EDAReport) -> dict[str, Any]:
    return {
        "total_events": report.total_events,
        "fraud_count": report.fraud_count,
        "fraud_rate": report.fraud_rate,
        "amount_mean_cents": report.amount_mean_cents,
        "amount_median_cents": report.amount_median_cents,
        "amount_p99_cents": report.amount_p99_cents,
        "missing_amount_pct": report.missing_amount_pct,
        "missing_device_pct": report.missing_device_pct,
        "unique_merchants": report.unique_merchants,
        "unique_devices": report.unique_devices,
        "top_merchants_by_fraud": report.top_merchants_by_fraud,
        "velocity_stats": report.velocity_stats,
    }
