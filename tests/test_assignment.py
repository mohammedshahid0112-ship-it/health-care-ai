"""Unit tests for Feature 2: Intelligent Territory & Workload Assignment."""

from __future__ import annotations

from pathlib import Path

from src.database.db import get_lead, list_assignment_logs, list_reps_with_load, update_rep_availability
from src.database.seed import seed_database_if_empty
from src.services.assignment import assign_lead_intelligently, auto_assign_unassigned_leads


def test_auto_assign_matches_region_and_cold_chain_and_balances_load(tmp_path: Path) -> None:
    db_path = tmp_path / "assign.db"
    seed_database_if_empty(db_path)

    results = auto_assign_unassigned_leads(db_path)
    assert len(results) >= 2

    # Keystone Vaccine Logistics Partners (Northeast, Vaccines & Cold-Chain) should go to Marcus Chen
    keystone = next(
        (res for res in results if get_lead(db_path, res.lead_id)["company_name"].startswith("Keystone")),
        None,
    )
    assert keystone is not None
    assert keystone.territory == "Northeast"
    assert keystone.assigned_rep_name == "Marcus Chen"
    assert keystone.rep_load_after == keystone.rep_load_before + 1

    logs = list_assignment_logs(db_path)
    assert len(logs) >= len(results)


def test_manual_override_and_availability_filtering(tmp_path: Path) -> None:
    db_path = tmp_path / "assign_override.db"
    seed_database_if_empty(db_path)

    reps = list_reps_with_load(db_path)
    first_rep = reps[0]
    second_rep = reps[1]

    # Mark first rep unavailable and verify intelligent routing skips them
    update_rep_availability(db_path, int(first_rep["id"]), is_available=False)
    results = auto_assign_unassigned_leads(db_path)
    assert all(r.assigned_rep_id != int(first_rep["id"]) for r in results)

    # Test manual override logs properly
    target_lead_id = results[0].lead_id
    override_res = assign_lead_intelligently(db_path, target_lead_id, override_rep_id=int(second_rep["id"]))
    assert override_res.assigned_rep_id == int(second_rep["id"])
    assert "override" in override_res.rationale.lower()
