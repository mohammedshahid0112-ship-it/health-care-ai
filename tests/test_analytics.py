"""Unit tests for Feature 5: Predictive Analytics Engine."""

from __future__ import annotations

from pathlib import Path

from src.database.db import create_lead, init_db
from src.database.seed import seed_database_if_empty
from src.models import LeadInput
from src.services.analytics import compute_dashboard_snapshot


def test_dashboard_snapshot_reflects_live_sqlite_and_ml_forecast(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.db"
    seed_database_if_empty(db_path)

    snap_before = compute_dashboard_snapshot(db_path)
    kpis_before = snap_before["kpis"]

    assert snap_before["model_status"]["is_trained"] is True
    assert kpis_before["total_active_leads"] == 12
    assert kpis_before["total_active_pipeline_value"] > 0
    assert kpis_before["ml_weighted_forecast_value"] is not None
    assert 0 < kpis_before["ml_weighted_forecast_value"] < kpis_before["total_active_pipeline_value"]
    assert kpis_before["at_risk_count"] >= 3
    assert kpis_before["historical_win_rate"] is not None
    assert len(snap_before["horizon_forecast_df"]) == 3

    # Adding a new active lead must immediately update live KPIs
    create_lead(
        db_path,
        LeadInput(
            company_name="Summit Oncology Health System",
            contact_name="Dr. Alex Rivera",
            contact_role="Chief Pharmacy Officer",
            email="arivera@summitonc.example-pharma.test",
            phone="617-555-0181",
            account_type="Hospital Network",
            therapeutic_area="Oncology",
            region="Northeast",
            city="Boston",
            state="MA",
            estimated_value=300_000.0,
            stage="Contract Negotiation",
            compliance_status="Verified",
            formulary_committee_engaged=True,
            engagement_count=6,
            days_since_last_contact=1,
        ),
    )

    snap_after = compute_dashboard_snapshot(db_path)
    assert snap_after["kpis"]["total_active_leads"] == 13
    assert snap_after["kpis"]["total_active_pipeline_value"] == kpis_before["total_active_pipeline_value"] + 300_000.0


def test_dashboard_snapshot_handles_untrained_model_honestly(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics_untrained.db"
    init_db(db_path)
    create_lead(
        db_path,
        LeadInput(
            company_name="Single Active Account",
            contact_name="Jamie Lin",
            contact_role="Procurement Lead",
            email="jlin@single.example-pharma.test",
            phone="415-555-0111",
            account_type="Hospital Network",
            therapeutic_area="Oncology",
            region="West Coast",
            city="San Francisco",
            state="CA",
            estimated_value=150_000.0,
            stage="Qualified",
        ),
    )

    snap = compute_dashboard_snapshot(db_path)
    assert snap["model_status"]["is_trained"] is False
    assert snap["kpis"]["ml_weighted_forecast_value"] is None
    assert snap["kpis"]["avg_ml_probability"] is None
    assert snap["kpis"]["total_active_pipeline_value"] == 150_000.0
