"""Feature 1: Explainable AI Lead Scoring.

Clearly separates two complementary scoring layers:
1. Deterministic Rule-Based Fit & Intent Score (0-100) with explicit point reasons.
2. Trained Scikit-learn LogisticRegression conversion probability model trained on
   historical Closed-Won / Closed-Lost leads from SQLite (never hardcoded).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.database.db import list_leads
from src.models import MLPredictionResult, RuleScoreResult, ScoreFactor

CATEGORICAL_FEATURES: list[str] = [
    "account_type",
    "therapeutic_area",
    "region",
    "lead_source",
    "compliance_status",
]

NUMERIC_FEATURES: list[str] = [
    "estimated_value",
    "cold_chain_required",
    "formulary_committee_engaged",
    "engagement_count",
    "days_since_last_contact",
]

MODEL_CACHE_FIELDS: tuple[str, ...] = tuple(
    CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["stage", "is_duplicate_of"]
)

ACCOUNT_TYPE_POINTS: dict[str, int] = {
    "Hospital Network": 20,
    "Specialty Pharmacy Chain": 20,
    "Regional Distributor": 16,
    "Biotech / Infusion Center": 16,
    "Clinical Research Org (CRO)": 13,
    "Independent Pharmacy Group": 10,
}

STAGE_POINTS: dict[str, int] = {
    "Contract Negotiation": 7,
    "Formulary Review": 5,
    "Qualified": 3,
    "New": 1,
    "Closed-Won": 7,
    "Closed-Lost": 0,
}


def compute_rule_score(lead: Mapping[str, Any]) -> RuleScoreResult:
    """Compute a deterministic, auditable 0-100 B2B pharma fit & intent score."""
    factors: list[ScoreFactor] = []

    # 1. Account Tier & Strategic Fit (max 20)
    account_type = str(lead.get("account_type", ""))
    acct_pts = ACCOUNT_TYPE_POINTS.get(account_type, 10)
    factors.append(
        ScoreFactor(
            factor="Account Tier & Volume Potential",
            points=acct_pts,
            max_points=20,
            reason=f"{account_type or 'General B2B'} segment fit (+{acct_pts}/20).",
        )
    )

    # 2. Compliance & Cold-Chain Readiness (max 20)
    compliance = str(lead.get("compliance_status", "Pending Audit"))
    cold_chain = bool(lead.get("cold_chain_required", False))
    if compliance == "Verified":
        comp_pts = 20
        comp_reason = "DSCSA / QA compliance verified (+20/20)."
    elif compliance == "Pending Audit":
        comp_pts = 9 if cold_chain else 11
        comp_reason = (
            "Compliance audit pending while cold-chain handling is required (+9/20)."
            if cold_chain
            else "Compliance documentation pending audit (+11/20)."
        )
    else:
        comp_pts = 2
        comp_reason = "Compliance documentation incomplete; procurement block risk (+2/20)."
    factors.append(
        ScoreFactor(
            factor="Compliance & Cold-Chain Readiness",
            points=comp_pts,
            max_points=20,
            reason=comp_reason,
        )
    )

    # 3. Formulary / P&T Committee Momentum (max 20)
    formulary = bool(lead.get("formulary_committee_engaged", False))
    stage = str(lead.get("stage", "New"))
    if formulary:
        form_pts = 20
        form_reason = "P&T / formulary committee actively engaged (+20/20)."
    elif stage in {"Formulary Review", "Contract Negotiation"}:
        form_pts = 11
        form_reason = f"Stage is {stage}, but formal P&T sponsorship unconfirmed (+11/20)."
    else:
        form_pts = 4
        form_reason = "Formulary committee not yet engaged (+4/20)."
    factors.append(
        ScoreFactor(
            factor="Formulary Committee Engagement",
            points=form_pts,
            max_points=20,
            reason=form_reason,
        )
    )

    # 4. Engagement Depth & Recency (max 25)
    engagement_count = max(0, int(lead.get("engagement_count", 0) or 0))
    days_last = max(0, int(lead.get("days_since_last_contact", 0) or 0))
    depth_pts = min(15, engagement_count * 2 + 1) if engagement_count > 0 else 0
    if days_last <= 3:
        recency_pts = 10
    elif days_last <= 7:
        recency_pts = 8
    elif days_last <= 14:
        recency_pts = 5
    elif days_last <= 21:
        recency_pts = 2
    else:
        recency_pts = 0
    eng_pts = depth_pts + recency_pts
    factors.append(
        ScoreFactor(
            factor="Engagement Depth & Recency",
            points=eng_pts,
            max_points=25,
            reason=f"{engagement_count} touchpoints; last contact {days_last} day(s) ago (+{eng_pts}/25).",
        )
    )

    # 5. Contract Value & Pipeline Stage (max 15)
    est_value = float(lead.get("estimated_value", 0.0) or 0.0)
    if est_value >= 400_000:
        val_pts = 8
    elif est_value >= 200_000:
        val_pts = 6
    elif est_value >= 100_000:
        val_pts = 4
    else:
        val_pts = 2
    stg_pts = STAGE_POINTS.get(stage, 1)
    deal_pts = val_pts + stg_pts
    factors.append(
        ScoreFactor(
            factor="Deal Value & Stage Progression",
            points=deal_pts,
            max_points=15,
            reason=f"${est_value:,.0f} ACV in '{stage}' stage (+{deal_pts}/15).",
        )
    )

    total = max(0, min(100, sum(f.points for f in factors)))
    if total >= 75:
        tier = "Hot"
    elif total >= 50:
        tier = "Warm"
    else:
        tier = "Cold"

    return RuleScoreResult(total_score=total, tier=tier, factors=factors)


def _records_to_feature_df(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Extract clean ML input columns without leaking target labels."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        rows.append(
            {
                "account_type": str(rec.get("account_type", "Hospital Network")),
                "therapeutic_area": str(rec.get("therapeutic_area", "Oncology")),
                "region": str(rec.get("region", "Northeast")),
                "lead_source": str(rec.get("lead_source", "Inbound Portal")),
                "compliance_status": str(rec.get("compliance_status", "Pending Audit")),
                "estimated_value": float(rec.get("estimated_value", 0.0) or 0.0),
                "cold_chain_required": int(bool(rec.get("cold_chain_required", False))),
                "formulary_committee_engaged": int(bool(rec.get("formulary_committee_engaged", False))),
                "engagement_count": int(rec.get("engagement_count", 0) or 0),
                "days_since_last_contact": int(rec.get("days_since_last_contact", 0) or 0),
            }
        )
    return pd.DataFrame(rows)


def _format_feature_label(raw_name: str) -> str:
    """Convert scikit-learn ColumnTransformer feature names into readable labels."""
    clean = raw_name.replace("cat__", "").replace("num__", "")
    return clean.replace("_", " ").title()


class LeadConversionModel:
    """Scikit-learn LogisticRegression classifier trained on historical closed leads."""

    MIN_TOTAL_CLOSED = 12
    MIN_PER_CLASS = 4

    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.is_trained: bool = False
        self.status_message: str = "Model not trained yet."
        self.metrics: dict[str, Any] = {}

    def train_from_records(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Train and evaluate the model strictly from Closed-Won / Closed-Lost records."""
        closed = [
            rec
            for rec in records
            if rec.get("stage") in {"Closed-Won", "Closed-Lost"} and rec.get("is_duplicate_of") is None
        ]
        won_count = sum(1 for r in closed if r.get("stage") == "Closed-Won")
        lost_count = sum(1 for r in closed if r.get("stage") == "Closed-Lost")

        if len(closed) < self.MIN_TOTAL_CLOSED or won_count < self.MIN_PER_CLASS or lost_count < self.MIN_PER_CLASS:
            self.pipeline = None
            self.is_trained = False
            self.status_message = (
                f"Model not trained: need at least {self.MIN_TOTAL_CLOSED} closed leads "
                f"(>= {self.MIN_PER_CLASS} Closed-Won and >= {self.MIN_PER_CLASS} Closed-Lost). "
                f"Found {won_count} Won, {lost_count} Lost."
            )
            self.metrics = {
                "is_trained": False,
                "total_closed": len(closed),
                "won_count": won_count,
                "lost_count": lost_count,
            }
            return self.metrics

        x_df = _records_to_feature_df(closed)
        y = np.array([1 if r["stage"] == "Closed-Won" else 0 for r in closed], dtype=int)

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                ("num", StandardScaler(), NUMERIC_FEATURES),
            ]
        )

        # Evaluate out-of-sample first using stratified holdout split
        x_train, x_test, y_train, y_test = train_test_split(
            x_df, y, test_size=0.25, random_state=42, stratify=y
        )
        eval_pipe = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        eval_pipe.fit(x_train, y_train)
        y_pred = eval_pipe.predict(x_test)
        y_prob = eval_pipe.predict_proba(x_test)[:, 1]

        roc_auc: float | None = None
        if len(np.unique(y_test)) > 1:
            roc_auc = round(float(roc_auc_score(y_test, y_prob)), 3)

        # Fit final deployment pipeline on all closed historical leads
        full_pipe = Pipeline(
            steps=[
                (
                    "prep",
                    ColumnTransformer(
                        transformers=[
                            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                            ("num", StandardScaler(), NUMERIC_FEATURES),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        full_pipe.fit(x_df, y)

        self.pipeline = full_pipe
        self.is_trained = True
        self.metrics = {
            "is_trained": True,
            "algorithm": "Scikit-learn LogisticRegression",
            "total_closed": len(closed),
            "won_count": won_count,
            "lost_count": lost_count,
            "train_size": int(len(x_train)),
            "test_size": int(len(x_test)),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 3),
            "roc_auc": roc_auc,
        }
        self.status_message = (
            f"Trained on {len(closed)} historical closed leads "
            f"(Holdout Accuracy: {self.metrics['accuracy']:.1%}"
            + (f", ROC-AUC: {roc_auc:.3f}" if roc_auc is not None else "")
            + ")."
        )
        return self.metrics

    def predict_lead(self, lead: Mapping[str, Any]) -> MLPredictionResult:
        """Predict conversion probability and compute per-feature log-odds contributions."""
        return self.predict_leads([lead])[0]

    def predict_leads(self, leads: Sequence[Mapping[str, Any]]) -> list[MLPredictionResult]:
        """Predict and explain multiple leads with one vectorized model pass."""
        if not leads:
            return []

        if not self.is_trained or self.pipeline is None:
            return [
                MLPredictionResult(
                    is_trained=False,
                    conversion_probability=None,
                    predicted_label="Unavailable",
                    status_message=self.status_message,
                    top_drivers=[],
                    model_metrics=dict(self.metrics),
                )
                for _ in leads
            ]

        prep: ColumnTransformer = self.pipeline.named_steps["prep"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        transformed = prep.transform(_records_to_feature_df(leads))
        probabilities = clf.predict_proba(transformed)[:, 1]
        coefs = clf.coef_[0]
        feat_names = prep.get_feature_names_out()

        results: list[MLPredictionResult] = []
        for index, probability in enumerate(probabilities):
            transformed_row = transformed[index]
            dense_vec = (
                transformed_row.toarray()[0]
                if hasattr(transformed_row, "toarray")
                else np.asarray(transformed_row)
            )
            contributions: list[dict[str, Any]] = []
            for fname, val, coef in zip(feat_names, dense_vec, coefs):
                impact = float(val * coef)
                if abs(impact) < 1e-4:
                    continue
                contributions.append(
                    {
                        "feature": _format_feature_label(str(fname)),
                        "impact": round(impact, 3),
                        "direction": "Positive" if impact > 0 else "Negative",
                    }
                )

            contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
            prob = float(probability)
            results.append(
                MLPredictionResult(
                    is_trained=True,
                    conversion_probability=round(prob, 4),
                    predicted_label="Likely Won" if prob >= 0.5 else "Likely Lost",
                    status_message=self.status_message,
                    top_drivers=contributions[:5],
                    model_metrics=dict(self.metrics),
                )
            )
        return results


@lru_cache(maxsize=4)
def _train_model_from_signature(
    records: tuple[tuple[object, ...], ...],
) -> LeadConversionModel:
    """Train once per distinct set of model-relevant lead values."""
    model = LeadConversionModel()
    model.train_from_records([dict(zip(MODEL_CACHE_FIELDS, row)) for row in records])
    return model


def train_model_from_records(records: Sequence[Mapping[str, Any]]) -> LeadConversionModel:
    """Return a cached model for the current model-relevant lead values."""
    closed_records = [
        record
        for record in records
        if record.get("stage") in {"Closed-Won", "Closed-Lost"}
    ]
    signature = tuple(
        tuple(record.get(field) for field in MODEL_CACHE_FIELDS)
        for record in closed_records
    )
    return _train_model_from_signature(signature)


def train_model_from_db(db_path: Path) -> LeadConversionModel:
    """Convenience helper to train LeadConversionModel directly from SQLite."""
    return train_model_from_records(list_leads(db_path, include_merged=False))
