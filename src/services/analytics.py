"""Feature 5: Predictive Analytics Engine.

Computes live pipeline KPIs, stage funnel breakdowns, territory/rep workload
utilization, revenue at risk, and 30/60/90-day ML-weighted revenue forecasts
directly from SQLite records and the trained Scikit-learn conversion model.
Never hardcodes synthetic metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ACTIVE_STAGES, PIPELINE_STAGES, get_settings
from src.database.db import list_leads, list_reps_with_load
from src.services.rescue_copilot import assess_rescue_risk
from src.services.scoring import LeadConversionModel, compute_rule_score

STAGE_HORIZON_MAP: dict[str, str] = {
    "Contract Negotiation": "0-30 Days (Near-Term)",
    "Formulary Review": "31-60 Days (Mid-Term)",
    "Qualified": "61-90 Days (Early Pipeline)",
    "New": "61-90 Days (Early Pipeline)",
}

HORIZON_ORDER: tuple[str, ...] = (
    "0-30 Days (Near-Term)",
    "31-60 Days (Mid-Term)",
    "61-90 Days (Early Pipeline)",
)


def build_enriched_leads_df(
    db_path: Path,
    *,
    model: LeadConversionModel | None = None,
    stall_days_threshold: int | None = None,
) -> tuple[pd.DataFrame, LeadConversionModel]:
    """Load non-merged leads from SQLite and enrich with Rule Score, ML Probability, and Risk."""
    leads = list_leads(db_path, include_merged=False)
    active_model = model if model is not None else LeadConversionModel()
    if model is None:
        active_model.train_from_records(leads)

    threshold = stall_days_threshold if stall_days_threshold is not None else get_settings().stall_days_threshold

    if not leads:
        empty_df = pd.DataFrame(
            columns=[
                "id",
                "company_name",
                "stage",
                "region",
                "therapeutic_area",
                "account_type",
                "estimated_value",
                "rule_score",
                "rule_tier",
                "ml_probability",
                "expected_revenue",
                "rescue_risk_score",
                "rescue_risk_level",
                "assigned_rep_name",
            ]
        )
        return empty_df, active_model

    enriched_rows: list[dict[str, Any]] = []
    for lead in leads:
        rule_res = compute_rule_score(lead)
        ml_res = active_model.predict_lead(lead)
        risk = assess_rescue_risk(lead, stall_days_threshold=threshold)

        row = dict(lead)
        row["rule_score"] = rule_res.total_score
        row["rule_tier"] = rule_res.tier
        row["ml_probability"] = ml_res.conversion_probability
        row["ml_label"] = ml_res.predicted_label
        row["expected_revenue"] = (
            round(float(lead["estimated_value"]) * ml_res.conversion_probability, 2)
            if ml_res.is_trained and ml_res.conversion_probability is not None and lead["stage"] in ACTIVE_STAGES
            else None
        )
        row["rescue_risk_score"] = risk.risk_score
        row["rescue_risk_level"] = risk.risk_level
        row["is_at_risk"] = bool(lead["stage"] in ACTIVE_STAGES and risk.risk_score >= 40)
        enriched_rows.append(row)

    return pd.DataFrame(enriched_rows), active_model


def compute_dashboard_snapshot(
    db_path: Path,
    *,
    stall_days_threshold: int | None = None,
) -> dict[str, Any]:
    """Compute all live KPIs, breakdowns, and predictive forecasts from SQLite."""
    df, model = build_enriched_leads_df(db_path, stall_days_threshold=stall_days_threshold)
    reps = list_reps_with_load(db_path)

    rep_workload_df = pd.DataFrame(reps)
    if not rep_workload_df.empty:
        rep_workload_df["utilization_pct"] = (
            rep_workload_df["active_lead_count"] / rep_workload_df["max_capacity"].clip(lower=1) * 100.0
        ).round(1)
    else:
        rep_workload_df = pd.DataFrame(
            columns=["id", "name", "region", "active_lead_count", "max_capacity", "utilization_pct"]
        )

    if df.empty:
        return {
            "kpis": {
                "total_active_leads": 0,
                "total_active_pipeline_value": 0.0,
                "ml_weighted_forecast_value": None,
                "revenue_at_risk": 0.0,
                "at_risk_count": 0,
                "historical_win_rate": None,
                "avg_rule_score": 0.0,
                "avg_ml_probability": None,
            },
            "model_status": {"is_trained": False, "status_message": model.status_message, "metrics": model.metrics},
            "stage_funnel_df": pd.DataFrame(columns=["stage", "lead_count", "total_value", "avg_rule_score"]),
            "region_summary_df": pd.DataFrame(columns=["region", "active_leads", "pipeline_value", "weighted_forecast", "at_risk_value"]),
            "therapeutic_summary_df": pd.DataFrame(columns=["therapeutic_area", "active_leads", "pipeline_value", "avg_ml_probability"]),
            "horizon_forecast_df": pd.DataFrame(columns=["horizon", "lead_count", "gross_value", "ml_weighted_value"]),
            "rep_workload_df": rep_workload_df,
            "enriched_leads_df": df,
        }

    active_df = df[df["stage"].isin(ACTIVE_STAGES)].copy()
    closed_df = df[df["stage"].isin(["Closed-Won", "Closed-Lost"])].copy()

    won_count = int((closed_df["stage"] == "Closed-Won").sum())
    closed_count = int(len(closed_df))
    historical_win_rate = round(won_count / closed_count, 4) if closed_count > 0 else None

    total_active_value = float(active_df["estimated_value"].sum()) if not active_df.empty else 0.0
    at_risk_df = active_df[active_df["is_at_risk"]] if not active_df.empty else active_df
    revenue_at_risk = float(at_risk_df["estimated_value"].sum()) if not at_risk_df.empty else 0.0

    if model.is_trained and not active_df.empty:
        ml_weighted_forecast = round(float(active_df["expected_revenue"].dropna().sum()), 2)
        avg_ml_prob = round(float(active_df["ml_probability"].dropna().mean()), 4)
    else:
        ml_weighted_forecast = None
        avg_ml_prob = None

    avg_rule_score = round(float(active_df["rule_score"].mean()), 1) if not active_df.empty else 0.0

    # Stage Funnel (ordered cleanly across PIPELINE_STAGES)
    stage_rows: list[dict[str, Any]] = []
    for stage in PIPELINE_STAGES:
        sub = df[df["stage"] == stage]
        stage_rows.append(
            {
                "stage": stage,
                "lead_count": int(len(sub)),
                "total_value": float(sub["estimated_value"].sum()) if not sub.empty else 0.0,
                "avg_rule_score": round(float(sub["rule_score"].mean()), 1) if not sub.empty else 0.0,
            }
        )
    stage_funnel_df = pd.DataFrame(stage_rows)

    # Territory / Region Summary (Active Pipeline)
    if not active_df.empty:
        region_rows: list[dict[str, Any]] = []
        for region, grp in active_df.groupby("region", sort=True):
            risk_val = float(grp.loc[grp["is_at_risk"], "estimated_value"].sum())
            weighted_val = float(grp["expected_revenue"].dropna().sum()) if model.is_trained else None
            region_rows.append(
                {
                    "region": region,
                    "active_leads": int(len(grp)),
                    "pipeline_value": float(grp["estimated_value"].sum()),
                    "weighted_forecast": weighted_val,
                    "at_risk_value": risk_val,
                }
            )
        region_summary_df = pd.DataFrame(region_rows).sort_values("pipeline_value", ascending=False)

        ta_rows: list[dict[str, Any]] = []
        for ta, grp in active_df.groupby("therapeutic_area", sort=True):
            ta_rows.append(
                {
                    "therapeutic_area": ta,
                    "active_leads": int(len(grp)),
                    "pipeline_value": float(grp["estimated_value"].sum()),
                    "avg_ml_probability": round(float(grp["ml_probability"].dropna().mean()), 4)
                    if model.is_trained
                    else None,
                }
            )
        therapeutic_summary_df = pd.DataFrame(ta_rows).sort_values("pipeline_value", ascending=False)

        active_df["horizon"] = active_df["stage"].map(STAGE_HORIZON_MAP).fillna("61-90 Days (Early Pipeline)")
        horizon_rows: list[dict[str, Any]] = []
        for horizon in HORIZON_ORDER:
            h_grp = active_df[active_df["horizon"] == horizon]
            horizon_rows.append(
                {
                    "horizon": horizon,
                    "lead_count": int(len(h_grp)),
                    "gross_value": float(h_grp["estimated_value"].sum()) if not h_grp.empty else 0.0,
                    "ml_weighted_value": float(h_grp["expected_revenue"].dropna().sum())
                    if (model.is_trained and not h_grp.empty)
                    else (0.0 if model.is_trained else None),
                }
            )
        horizon_forecast_df = pd.DataFrame(horizon_rows)
    else:
        region_summary_df = pd.DataFrame(
            columns=["region", "active_leads", "pipeline_value", "weighted_forecast", "at_risk_value"]
        )
        therapeutic_summary_df = pd.DataFrame(
            columns=["therapeutic_area", "active_leads", "pipeline_value", "avg_ml_probability"]
        )
        horizon_forecast_df = pd.DataFrame(
            columns=["horizon", "lead_count", "gross_value", "ml_weighted_value"]
        )

    return {
        "kpis": {
            "total_active_leads": int(len(active_df)),
            "total_active_pipeline_value": total_active_value,
            "ml_weighted_forecast_value": ml_weighted_forecast,
            "revenue_at_risk": revenue_at_risk,
            "at_risk_count": int(len(at_risk_df)),
            "historical_win_rate": historical_win_rate,
            "avg_rule_score": avg_rule_score,
            "avg_ml_probability": avg_ml_prob,
        },
        "model_status": {
            "is_trained": model.is_trained,
            "status_message": model.status_message,
            "metrics": model.metrics,
        },
        "stage_funnel_df": stage_funnel_df,
        "region_summary_df": region_summary_df,
        "therapeutic_summary_df": therapeutic_summary_df,
        "horizon_forecast_df": horizon_forecast_df,
        "rep_workload_df": rep_workload_df,
        "enriched_leads_df": df,
    }
