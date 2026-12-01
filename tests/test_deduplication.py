"""Unit tests for Feature 4: Smart Duplicate Lead Detection & Safe Merge."""

from __future__ import annotations

from pathlib import Path

from src.database.db import get_lead, list_interactions, list_leads
from src.database.seed import seed_database_if_empty
from src.services.deduplication import (
    find_duplicates_for_candidate,
    merge_duplicate_lead,
    scan_existing_duplicates,
)


def test_candidate_duplicate_detection_flags_matching_org_and_phone(tmp_path: Path) -> None:
    db_path = tmp_path / "dedup_cand.db"
    seed_database_if_empty(db_path)

    matches = find_duplicates_for_candidate(
        db_path,
        {
            "company_name": "Northeast Oncology Associates",
            "contact_name": "Sarah Whitman",
            "email": "s.whitman@ne-oncology.example-pharma.test",
            "phone": "617-555-0142",
            "city": "Boston",
            "state": "MA",
        },
        threshold=0.72,
    )
    assert len(matches) >= 1
    assert matches[0].similarity_score >= 0.88
    assert "Exact Email" in matches[0].matched_fields


def test_scan_existing_duplicates_and_merge_safely(tmp_path: Path) -> None:
    db_path = tmp_path / "dedup_merge.db"
    seed_database_if_empty(db_path)

    pairs = scan_existing_duplicates(db_path, threshold=0.72)
    assert len(pairs) >= 2

    top_pair = pairs[0]
    lead_a = top_pair["lead_a"]
    lead_b = top_pair["lead_b"]
    total_eng_before = int(lead_a["engagement_count"]) + int(lead_b["engagement_count"])
    active_before = len(list_leads(db_path, include_merged=False))

    merge_duplicate_lead(db_path, primary_lead_id=int(lead_a["id"]), duplicate_lead_id=int(lead_b["id"]))

    active_after = len(list_leads(db_path, include_merged=False))
    merged_primary = get_lead(db_path, int(lead_a["id"]))
    archived_dup = get_lead(db_path, int(lead_b["id"]))

    assert active_after == active_before - 1
    assert merged_primary is not None
    assert merged_primary["engagement_count"] == total_eng_before
    assert archived_dup is not None
    assert archived_dup["is_duplicate_of"] == int(lead_a["id"])
    assert len(list_interactions(db_path, int(lead_a["id"]))) >= 2
