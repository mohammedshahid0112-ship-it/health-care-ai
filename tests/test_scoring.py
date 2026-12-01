"""Unit tests for Feature 1: Explainable AI Lead Scoring."""

from __future__ import annotations

from pathlib import Path

from src.database.db import list_leads, update_lead_fields
from src.database.seed import seed_database_if_empty
from src.services.scoring import LeadConversionModel, compute_rule_score, train_model_from_db


def test_rule_score_distinguishes_hot_vs_cold_lead() -> None:
    hot_lead = {
        "account_type": "Hospital Network",
        "compliance_status": "Verified",
        "cold_chain_required": True,
        "formulary_committee_engaged": True,
        "stage": "Contract Negotiation",
        "engagement_count": 8,
        "days_since_last_contact": 2,
        "estimated_value": 520_000.0,
    }
    cold_lead = {
        "account_type": "Independent Pharmacy Group",
        "compliance_status": "Incomplete",
        "cold_chain_required": True,
        "formulary_committee_engaged": False,
        "stage": "New",
        "engagement_count": 1,
        "days_since_last_contact": 30,
        "estimated_value": 45_000.0,
    }

    hot_res = compute_rule_score(hot_lead)
    cold_res = compute_rule_score(cold_lead)

    assert hot_res.total_score >= 85
    assert hot_res.tier == "Hot"
    assert len(hot_res.factors) == 5
    assert cold_res.total_score < 40
    assert cold_res.tier == "Cold"


def test_ml_model_reports_untrained_honestly_when_history_insufficient() -> None:
    model = LeadConversionModel()
    metrics = model.train_from_records(
        [
            {"stage": "Closed-Won", "account_type": "Hospital Network"},
            {"stage": "Closed-Lost", "account_type": "Regional Distributor"},
        ]
    )
    assert metrics["is_trained"] is False

    pred = model.predict_lead({"account_type": "Hospital Network"})
    assert pred.is_trained is False
    assert pred.conversion_probability is None
    assert "not trained" in pred.status_message.lower()


def test_ml_model_trains_and_explains_from_seeded_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "scoring.db"
    seed_database_if_empty(db_path)

    model = train_model_from_db(db_path)
    assert model.is_trained is True
    assert model.metrics["total_closed"] >= 50
    assert 0.5 <= model.metrics["accuracy"] <= 1.0

    strong_prob = model.predict_lead(
        {
            "account_type": "Hospital Network",
            "therapeutic_area": "Oncology",
            "region": "Northeast",
            "lead_source": "Medical Congress",
            "compliance_status": "Verified",
            "estimated_value": 500_000.0,
            "cold_chain_required": 1,
            "formulary_committee_engaged": 1,
            "engagement_count": 9,
            "days_since_last_contact": 2,
        }
    )
    weak_prob = model.predict_lead(
        {
            "account_type": "Independent Pharmacy Group",
            "therapeutic_area": "Cardiology & Metabolic",
            "region": "Southeast",
            "lead_source": "Outbound SDR",
            "compliance_status": "Incomplete",
            "estimated_value": 60_000.0,
            "cold_chain_required": 0,
            "formulary_committee_engaged": 0,
            "engagement_count": 1,
            "days_since_last_contact": 35,
        }
    )

    assert strong_prob.is_trained is True
    assert strong_prob.conversion_probability is not None
    assert weak_prob.conversion_probability is not None
    assert strong_prob.conversion_probability > weak_prob.conversion_probability
    assert len(strong_prob.top_drivers) > 0


def test_trained_model_is_reused_until_training_data_changes(tmp_path: Path) -> None:
    db_path = tmp_path / "scoring_cache.db"
    seed_database_if_empty(db_path)

    first_model = train_model_from_db(db_path)
    assert train_model_from_db(db_path) is first_model

    closed_lead = next(lead for lead in list_leads(db_path) if lead["stage"] == "Closed-Won")
    update_lead_fields(
        db_path,
        int(closed_lead["id"]),
        {"engagement_count": int(closed_lead["engagement_count"]) + 1},
    )

    assert train_model_from_db(db_path) is not first_model
