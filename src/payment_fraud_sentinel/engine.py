"""ML / quantitative engine for payment-fraud-sentinel.

Trains a LightGBM classifier (fallback to logistic regression) on fraud labels,
scores transactions, evaluates PR-AUC / recall@K, and computes expected net loss
under cost-weighted decision thresholds. All monetary math uses exact Decimal /
integer cents.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # LightGBM preferred; scikit-learn fallback keeps the module importable
    from lightgbm import LGBMClassifier

    _HAS_LGBM = True
except Exception:  # noqa: BLE001
    _HAS_LGBM = False

FEATURE_COLUMNS = [
    "amount_cents",
    "velocity_60m",
    "channel",
    "country",
    "mcc",
]


@dataclass
class ModelArtifact:
    pipeline: Pipeline
    feature_columns: list[str]
    threshold: float
    metrics: dict[str, float]


@dataclass
class EvaluationReport:
    pr_auc: float
    roc_auc: float
    recall_at_k: dict[int, float]
    expected_loss_cents: dict[str, int]
    threshold: float


def build_pipeline() -> Pipeline:
    numeric = ["amount_cents", "velocity_60m"]
    categorical = ["channel", "country", "mcc"]
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
    )
    if _HAS_LGBM:
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
    else:
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, n_jobs=1)
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def train_model(
    df: pd.DataFrame,
    label_column: str = "is_fraud",
) -> ModelArtifact:
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df = df.copy()
            df[col] = 0.0 if col == "velocity_60m" else ""
    feature_df = df[FEATURE_COLUMNS].copy()
    feature_df["velocity_60m"] = pd.to_numeric(feature_df["velocity_60m"], errors="coerce").fillna(0)
    y = df[label_column].astype(int).values
    if len(np.unique(y)) < 2:
        raise ValueError("Training requires both fraud and non-fraud labels")
    pipe = build_pipeline()
    pipe.fit(feature_df, y)
    proba = pipe.predict_proba(feature_df)[:, 1]
    pr_auc = average_precision_score(y, proba)
    roc_auc = roc_auc_score(y, proba)
    precision, recall, thresholds = precision_recall_curve(y, proba)
    # Choose threshold maximizing F1 while keeping recall >= 0.70 when possible.
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    eligible = recall >= 0.70
    if eligible.any():
        idx = int(np.argmax(np.where(eligible, f1, -1.0)))
    else:
        idx = int(np.argmax(f1))
    threshold = float(thresholds[idx]) if idx < len(thresholds) else 0.5
    metrics = {"pr_auc": float(pr_auc), "roc_auc": float(roc_auc), "threshold": threshold}
    return ModelArtifact(pipeline=pipe, feature_columns=FEATURE_COLUMNS, threshold=threshold, metrics=metrics)


def score_transactions(artifact: ModelArtifact, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in artifact.feature_columns:
        if col not in df.columns:
            df[col] = 0.0 if col == "velocity_60m" else ""
    feature_df = df[artifact.feature_columns].copy()
    feature_df["velocity_60m"] = pd.to_numeric(feature_df["velocity_60m"], errors="coerce").fillna(0)
    proba = artifact.pipeline.predict_proba(feature_df)[:, 1]
    out = df.copy()
    out["fraud_score"] = proba
    out["predicted_fraud"] = (proba >= artifact.threshold).astype(int)
    return out


def expected_loss_cents(
    total_tx: int,
    fraud_rate: Decimal,
    recall: Decimal,
    fpr: Decimal,
    fn_cost_cents: int,
    fp_cost_cents: int,
) -> int:
    fraud_tx = Decimal(total_tx) * fraud_rate
    legit_tx = Decimal(total_tx) - fraud_tx
    missed_fraud = fraud_tx * (Decimal("1") - recall)
    false_positives = legit_tx * fpr
    total_cents = missed_fraud * Decimal(fn_cost_cents) + false_positives * Decimal(fp_cost_cents)
    return int(total_cents.quantize(Decimal("1")))


def evaluate(
    artifact: ModelArtifact,
    df: pd.DataFrame,
    label_column: str = "is_fraud",
    fn_cost_cents: int = 14000,
    fp_cost_cents: int = 1200,
) -> EvaluationReport:
    scored = score_transactions(artifact, df)
    y = df[label_column].astype(int).values
    proba = scored["fraud_score"].values
    pr_auc = average_precision_score(y, proba)
    roc_auc = roc_auc_score(y, proba)
    precision, recall, thresholds = precision_recall_curve(y, proba)
    recall_at_k: dict[int, float] = {}
    for k in (50, 100, 200, 500):
        top_k = int(np.ceil(len(y) * k / 100.0))
        order = np.argsort(-proba)
        top_labels = y[order[:top_k]]
        recall_at_k[k] = float(top_labels.sum() / max(1, int(y.sum())))
    threshold = artifact.threshold
    predicted = (proba >= threshold).astype(int)
    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    tn = int(((predicted == 0) & (y == 0)).sum())
    model_recall = Decimal(tp) / Decimal(max(1, tp + fn))
    model_fpr = Decimal(fp) / Decimal(max(1, fp + tn))
    total_tx = len(y)
    fraud_rate = Decimal(int(y.sum())) / Decimal(total_tx)
    loss_cents = expected_loss_cents(
        total_tx=total_tx,
        fraud_rate=fraud_rate,
        recall=model_recall,
        fpr=model_fpr,
        fn_cost_cents=fn_cost_cents,
        fp_cost_cents=fp_cost_cents,
    )
    baseline_loss_cents = expected_loss_cents(
        total_tx=total_tx,
        fraud_rate=fraud_rate,
        recall=Decimal("0.00"),
        fpr=Decimal("0.00"),
        fn_cost_cents=fn_cost_cents,
        fp_cost_cents=fp_cost_cents,
    )
    return EvaluationReport(
        pr_auc=float(pr_auc),
        roc_auc=float(roc_auc),
        recall_at_k=recall_at_k,
        expected_loss_cents={
            "model_cents": loss_cents,
            "baseline_all_fraud_cents": baseline_loss_cents,
            "savings_cents": max(0, baseline_loss_cents - loss_cents),
        },
        threshold=threshold,
    )


def save_artifact(artifact: ModelArtifact, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: Path | str) -> ModelArtifact:
    return joblib.load(path)
