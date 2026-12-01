"""Unit tests for SQLite schema, input validation, and synthetic seeding."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.database.db import (
    add_interaction,
    create_lead,
    get_lead,
    init_db,
    list_leads,
    list_reps_with_load,
    update_lead_fields,
)
from src.database.seed import seed_database_if_empty
from src.models import LeadInput, validate_lead_input


def test_seed_creates_synthetic_reps_and_leads(tmp_path: Path) -> None:
    db_path = tmp_path / "test_seed.db"
    seeded_first = seed_database_if_empty(db_path)
    seeded_second = seed_database_if_empty(db_path)

    assert seeded_first is True
    assert seeded_second is False

    leads = list_leads(db_path)
    reps = list_reps_with_load(db_path)
    assert len(reps) == 8
    assert len(leads) >= 65

    stages = {lead["stage"] for lead in leads}
    assert "Closed-Won" in stages
    assert "Closed-Lost" in stages
    assert "Formulary Review" in stages


def test_lead_validation_rejects_bad_email_and_value() -> None:
    bad_payload = LeadInput(
        company_name="A",
        contact_name="B",
        contact_role="VP",
        email="not-an-email",
        phone="123",
        account_type="Hospital Network",
        therapeutic_area="Oncology",
        region="Northeast",
        city="Boston",
        state="MA",
        estimated_value=-500,
    )
    errors = validate_lead_input(bad_payload)
    assert len(errors) >= 4


def test_create_update_and_interaction_updates_db(tmp_path: Path) -> None:
    db_path = tmp_path / "test_crud.db"
    init_db(db_path)

    lead_id = create_lead(
        db_path,
        LeadInput(
            company_name="Test BioHealth Partners LLC",
            contact_name="Jordan Lee",
            contact_role="Procurement Director",
            email="jlee@biohealth.example-pharma.test",
            phone="(617) 555-0199",
            account_type="Hospital Network",
            therapeutic_area="Oncology",
            region="Northeast",
            city="Boston",
            state="MA",
            estimated_value=250000.0,
            days_since_last_contact=12,
        ),
    )

    lead = get_lead(db_path, lead_id)
    assert lead is not None
    assert lead["normalized_company"] == "test biohealth partners"
    assert lead["normalized_phone"] == "6175550199"

    update_lead_fields(db_path, lead_id, {"stage": "Qualified", "formulary_committee_engaged": True})
    add_interaction(db_path, lead_id, "Call", "Discussed cold-chain SLA.", sentiment="Positive", days_ago=0)

    updated = get_lead(db_path, lead_id)
    assert updated is not None
    assert updated["stage"] == "Qualified"
    assert updated["formulary_committee_engaged"] == 1
    assert updated["engagement_count"] == 2
    assert updated["days_since_last_contact"] == 0

    with pytest.raises(ValueError):
        update_lead_fields(db_path, lead_id, {"unknown_column": "nope"})
