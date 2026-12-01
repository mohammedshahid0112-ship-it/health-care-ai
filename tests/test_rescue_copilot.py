"""Unit tests for Feature 3: AI Opportunity Rescue Copilot."""

from __future__ import annotations

from pathlib import Path

import requests

from src.config import Settings
from src.database.db import list_rescue_logs
from src.database.seed import seed_database_if_empty
from src.services.rescue_copilot import assess_rescue_risk, generate_rescue_plan, identify_at_risk_leads


def test_identify_at_risk_leads_flags_stalled_deals(tmp_path: Path) -> None:
    db_path = tmp_path / "rescue_risk.db"
    seed_database_if_empty(db_path)

    at_risk = identify_at_risk_leads(db_path, min_risk_score=40)
    assert len(at_risk) >= 3
    top_risk = at_risk[0]["risk"]
    assert top_risk.risk_score >= 65
    assert top_risk.risk_level == "Critical"
    assert len(top_risk.triggers) >= 2

    healthy_risk = assess_rescue_risk(
        {
            "id": 999,
            "stage": "Contract Negotiation",
            "days_since_last_contact": 2,
            "blocker_tag": "",
            "compliance_status": "Verified",
            "cold_chain_required": True,
            "formulary_committee_engaged": True,
            "engagement_count": 8,
        }
    )
    assert healthy_risk.risk_level == "Healthy"
    assert healthy_risk.risk_score < 40


def test_rescue_copilot_offline_fallback_and_api_failure_fallback(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "rescue_plan.db"
    seed_database_if_empty(db_path)

    at_risk = identify_at_risk_leads(db_path, min_risk_score=40)
    lead_id = int(at_risk[0]["lead"]["id"])

    offline_settings = Settings(
        db_path=db_path,
        llm_provider="none",
        llm_api_key="",
        llm_model="",
        duplicate_threshold=0.72,
        stall_days_threshold=14,
    )
    offline_plan = generate_rescue_plan(db_path, lead_id, settings=offline_settings, save_log=True)
    assert offline_plan.generation_mode == "Local Rule-Based Copilot (no data leaves this machine)"
    assert len(offline_plan.next_best_actions) == 3
    assert offline_plan.outreach_draft

    # Simulate an enabled LLM key whose network request fails -> must gracefully fall back
    def fake_post(*args, **kwargs):
        raise requests.Timeout("Simulated API timeout")

    monkeypatch.setattr(requests, "post", fake_post)
    api_settings = Settings(
        db_path=db_path,
        llm_provider="openai",
        llm_api_key="sk-test-placeholder",
        llm_model="gpt-4o-mini",
        duplicate_threshold=0.72,
        stall_days_threshold=14,
    )
    fallback_plan = generate_rescue_plan(db_path, lead_id, settings=api_settings, save_log=True)
    assert fallback_plan.generation_mode == "Local Rule-Based Copilot (AI API unreachable, data stays on this machine)"
    assert len(fallback_plan.next_best_actions) == 3

    logs = list_rescue_logs(db_path, lead_id=lead_id)
    assert len(logs) == 2
