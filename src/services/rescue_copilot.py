"""Feature 3: AI Opportunity Rescue Copilot.

Detects stalled or at-risk pharmaceutical pipeline opportunities from live
SQLite signals and generates tailored B2B rescue playbooks. Uses an optional
LLM API (configured via environment variables) and automatically falls back to
a deterministic B2B pharma playbook engine when an API is unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests

from src.config import ACTIVE_STAGES, Settings, get_settings
from src.database.db import get_lead, list_interactions, list_leads, log_rescue_plan
from src.models import RescuePlan, RescueRisk


def assess_rescue_risk(lead: Mapping[str, Any], stall_days_threshold: int = 14) -> RescueRisk:
    """Compute deterministic stall & deal-drop risk (0-100) from live lead telemetry."""
    lead_id = int(lead.get("id", 0) or 0)
    stage = str(lead.get("stage", "New"))
    if stage not in ACTIVE_STAGES:
        return RescueRisk(
            lead_id=lead_id,
            risk_score=0,
            risk_level="Closed",
            triggers=[f"Opportunity is already closed ({stage})."],
        )

    score = 0
    triggers: list[str] = []

    days_last = int(lead.get("days_since_last_contact", 0) or 0)
    if days_last >= 28:
        score += 40
        triggers.append(f"Severe inactivity: {days_last} days since last touchpoint.")
    elif days_last >= 21:
        score += 32
        triggers.append(f"High inactivity: {days_last} days since last touchpoint.")
    elif days_last >= stall_days_threshold:
        score += 22
        triggers.append(f"Stalled beyond {stall_days_threshold}-day SLA ({days_last} days silent).")
    elif days_last >= 7:
        score += 8
        triggers.append(f"Follow-up aging ({days_last} days since last contact).")

    blocker = str(lead.get("blocker_tag", "") or "").strip()
    if blocker:
        score += 25
        triggers.append(f"Active deal blocker flagged: {blocker}.")

    compliance = str(lead.get("compliance_status", "Pending Audit"))
    cold_chain = bool(lead.get("cold_chain_required", False))
    if compliance == "Incomplete":
        score += 20
        triggers.append("Compliance documentation incomplete (DSCSA/QA gap).")
    elif compliance == "Pending Audit" and cold_chain:
        score += 12
        triggers.append("Cold-chain requirement awaiting compliance audit clearance.")
    elif compliance == "Pending Audit":
        score += 6
        triggers.append("Compliance audit still pending.")

    formulary = bool(lead.get("formulary_committee_engaged", False))
    if stage in {"Formulary Review", "Contract Negotiation"} and not formulary:
        score += 15
        triggers.append(f"In '{stage}' without confirmed P&T / formulary committee sponsorship.")

    engagement = int(lead.get("engagement_count", 0) or 0)
    if engagement <= 2 and days_last >= 10:
        score += 10
        triggers.append(f"Shallow stakeholder engagement ({engagement} total touchpoints).")

    score = max(0, min(100, score))
    if score >= 65:
        level = "Critical"
    elif score >= 40:
        level = "At Risk"
    else:
        level = "Healthy"

    if not triggers:
        triggers.append("Engagement cadence and compliance posture are healthy.")

    return RescueRisk(lead_id=lead_id, risk_score=score, risk_level=level, triggers=triggers)


def identify_at_risk_leads(
    db_path: Path,
    *,
    min_risk_score: int = 40,
    stall_days_threshold: int | None = None,
) -> list[dict[str, Any]]:
    """Return active pipeline leads sorted by rescue risk score and contract value."""
    threshold = stall_days_threshold if stall_days_threshold is not None else get_settings().stall_days_threshold
    at_risk: list[dict[str, Any]] = []
    for lead in list_leads(db_path, include_merged=False):
        if lead.get("stage") not in ACTIVE_STAGES:
            continue
        risk = assess_rescue_risk(lead, stall_days_threshold=threshold)
        if risk.risk_score >= min_risk_score:
            at_risk.append({"lead": lead, "risk": risk})

    at_risk.sort(
        key=lambda item: (item["risk"].risk_score, float(item["lead"]["estimated_value"])),
        reverse=True,
    )
    return at_risk


def _build_offline_playbook(
    lead: Mapping[str, Any],
    risk: RescueRisk,
    interactions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Deterministic B2B pharma rescue playbook used when no LLM API is available."""
    company = str(lead.get("company_name", "Account"))
    contact = str(lead.get("contact_name", "Procurement Lead"))
    role = str(lead.get("contact_role", "Pharmacy Decision Maker"))
    area = str(lead.get("therapeutic_area", "Specialty Pharma"))
    stage = str(lead.get("stage", "Qualified"))
    blocker = str(lead.get("blocker_tag", "") or "").strip()
    compliance = str(lead.get("compliance_status", "Pending Audit"))
    cold_chain = bool(lead.get("cold_chain_required", False))
    est_value = float(lead.get("estimated_value", 0.0) or 0.0)
    days_last = int(lead.get("days_since_last_contact", 0) or 0)

    last_note = str(interactions[0]["summary"]) if interactions else str(lead.get("notes", "") or "")

    blocker_lower = blocker.lower()
    if "cold-chain" in blocker_lower or (cold_chain and compliance != "Verified"):
        root_cause = (
            f"{company} is stalled in {stage} ({days_last} days silent) due to unresolved "
            f"cold-chain QA/excursion documentation."
        )
        actions = [
            f"Send the validated 2-8°C / ultra-low stability & excursion SLA packet directly to {contact} ({role}).",
            "Offer a 20-minute QA-to-QA technical call with our Cold-Chain Validation Engineer within 48 hours.",
            "Propose a conditional pilot shipment checklist so legal review runs in parallel with QA sign-off.",
        ]
        objection = (
            "If legal or QA raises thermal excursion liability: share third-party lane qualification data "
            "and automated real-time logger alerts with 4-hour replacement guarantee."
        )
    elif "budget" in blocker_lower or "formulary" in blocker_lower:
        root_cause = (
            f"{company} has paused {area} evaluation in {stage} around P&T reimbursement and budget impact."
        )
        actions = [
            f"Deliver a concise 1-page {area} Budget Impact & Total Cost of Care brief tailored to {role}.",
            "Request a 15-minute pre-P&T alignment check to address payer/reimbursement evidence gaps.",
            "Introduce volume-tiered rebate or phased quarterly onboarding to lower upfront budget commitment.",
        ]
        objection = (
            "If P&T flags acquisition cost: reframe around reduced infusion/readmission overhead and "
            "offer a risk-shared quarterly volume tier."
        )
    elif "compliance" in blocker_lower or compliance == "Incomplete":
        root_cause = (
            f"{company} (${est_value:,.0f} ACV) cannot advance from {stage} until DSCSA / vendor "
            "compliance onboarding documents are completed."
        )
        actions = [
            "Send a pre-filled DSCSA serialization & WDD compliance checklist highlighting the exact 2 missing items.",
            f"Loop in your compliance onboarding specialist with {contact} to close audit items in one call.",
            "Set a target compliance clearance date tied to Q1 supply allocation.",
        ]
        objection = (
            "If procurement cites audit bandwidth: provide our pre-verified vendor dossier packet to cut "
            "their internal QA review time in half."
        )
    elif "champion" in blocker_lower or "turnover" in blocker_lower:
        root_cause = (
            f"Momentum dropped at {company} ({days_last} days since last touch) following stakeholder transition."
        )
        actions = [
            f"Send an executive 3-bullet recap of prior {area} evaluation milestones to {contact}.",
            "Multi-thread by requesting an introduction to the interim Formulary Chair or Supply Director.",
            "Offer a fast 15-minute alignment briefing to confirm current quarter supply priorities.",
        ]
        objection = (
            "If the new stakeholder wants to restart evaluation from scratch: share the signed discovery "
            "requirements and prior clinical notes so they retain continuity."
        )
    elif "competitor" in blocker_lower:
        root_cause = (
            f"{company} is comparing our {area} offer against an incumbent wholesaler/supplier."
        )
        actions = [
            "Share a side-by-side reliability, fill-rate SLA, and cold-chain backup comparison matrix.",
            "Propose a dual-source secondary supply pilot (20% volume) to eliminate switching risk.",
            f"Schedule a clinical supply review with {contact} before the incumbent contract renewal window.",
        ]
        objection = (
            "If procurement resists switching disruption: propose a zero-disruption parallel backup allocation "
            "for critical SKUs first."
        )
    else:
        root_cause = (
            f"{company} (${est_value:,.0f} ACV) has gone {days_last} days without contact in '{stage}'."
            + (f" Last context: {last_note}" if last_note else "")
        )
        actions = [
            f"Send a value-first check-in to {contact} ({role}) summarizing open {stage} milestones.",
            "Share an updated lead-time & supply availability window for the upcoming quarter.",
            "Propose two concrete 15-minute slots this week to confirm timeline or close out blockers.",
        ]
        objection = (
            "If the account cites internal delays: confirm the exact decision milestone date and offer "
            "executive sponsor support to unblock review."
        )

    subject = f"Next steps for {company} — {area} supply & {stage} milestone"
    draft = (
        f"Hi {contact},\n\n"
        f"Following up on our {area} supply discussions for {company}. "
        f"Since our last touchpoint ({days_last} days ago), I wanted to make sure you have everything needed "
        f"to keep {stage} moving smoothly"
        + (f", especially around {blocker}" if blocker else "")
        + ".\n\n"
        f"Specifically, we can share:\n"
        f"- {actions[0]}\n"
        f"- {actions[1]}\n\n"
        f"Would you have 15 minutes this Tuesday or Thursday to align on next steps?\n\n"
        f"Best regards,\nPharmaLead Account Team"
    )

    return {
        "root_cause_summary": root_cause,
        "next_best_actions": actions,
        "objection_handling": objection,
        "outreach_subject": subject,
        "outreach_draft": draft,
    }


def _build_llm_prompt(
    lead: Mapping[str, Any],
    risk: RescueRisk,
    interactions: Sequence[Mapping[str, Any]],
) -> str:
    recent = [f"- ({i['days_ago']}d ago, {i['interaction_type']}): {i['summary']}" for i in interactions[:3]]
    return (
        "You are an enterprise B2B pharmaceutical sales rescue copilot. Never mention or invent patient data.\n"
        "Return STRICT valid JSON with keys: root_cause_summary (string), next_best_actions (array of 3 strings), "
        "objection_handling (string), outreach_subject (string), outreach_draft (string).\n\n"
        f"Account: {lead.get('company_name')} ({lead.get('account_type')}, {lead.get('region')})\n"
        f"Contact: {lead.get('contact_name')} - {lead.get('contact_role')}\n"
        f"Therapeutic Area: {lead.get('therapeutic_area')} | Cold-Chain Required: {bool(lead.get('cold_chain_required'))}\n"
        f"Stage: {lead.get('stage')} | ACV: ${float(lead.get('estimated_value', 0)):,.0f}\n"
        f"Compliance: {lead.get('compliance_status')} | Blocker: {lead.get('blocker_tag') or 'None'}\n"
        f"Risk Score: {risk.risk_score}/100 ({risk.risk_level})\n"
        f"Triggers: {'; '.join(risk.triggers)}\n"
        f"Recent Interactions:\n" + ("\n".join(recent) if recent else "- None logged")
    )


def _call_optional_llm(
    settings: Settings,
    lead: Mapping[str, Any],
    risk: RescueRisk,
    interactions: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    """Call OpenAI or Gemini REST API using env-configured credentials; return (payload, mode_label)."""
    if not settings.llm_enabled:
        return None, None

    prompt = _build_llm_prompt(lead, risk, interactions)
    try:
        if settings.llm_provider == "openai":
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.llm_model,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                },
                timeout=12,
            )
            resp.raise_for_status()
            raw_text = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(raw_text)
            mode = f"LLM API (OpenAI: {settings.llm_model})"
        elif settings.llm_provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.llm_model}:generateContent"
            )
            resp = requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": settings.llm_api_key,
                },
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
                },
                timeout=12,
            )
            resp.raise_for_status()
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_text)
            mode = f"LLM API (Gemini: {settings.llm_model})"
        else:
            return None, None

        required_keys = {
            "root_cause_summary",
            "next_best_actions",
            "objection_handling",
            "outreach_subject",
            "outreach_draft",
        }
        if not isinstance(parsed, dict) or not required_keys.issubset(parsed.keys()):
            return None, None
        actions = [str(a) for a in list(parsed["next_best_actions"])[:3]]
        if not actions:
            return None, None
        parsed["next_best_actions"] = actions
        return parsed, mode
    except (requests.RequestException, KeyError, IndexError, ValueError, TypeError):
        return None, None


def generate_rescue_plan(
    db_path: Path,
    lead_id: int,
    *,
    settings: Settings | None = None,
    save_log: bool = True,
) -> RescuePlan:
    """Generate an actionable Opportunity Rescue Copilot plan with guaranteed offline fallback."""
    lead = get_lead(db_path, lead_id)
    if lead is None:
        raise ValueError(f"Lead #{lead_id} not found.")

    active_settings = settings or get_settings()
    risk = assess_rescue_risk(lead, stall_days_threshold=active_settings.stall_days_threshold)
    interactions = list_interactions(db_path, lead_id)

    llm_payload, llm_mode = _call_optional_llm(active_settings, lead, risk, interactions)
    if llm_payload is not None and llm_mode is not None:
        payload = llm_payload
        generation_mode = llm_mode
    else:
        payload = _build_offline_playbook(lead, risk, interactions)
        generation_mode = (
            "Local Rule-Based Copilot (AI API unreachable, data stays on this machine)"
            if active_settings.llm_enabled
            else "Local Rule-Based Copilot (no data leaves this machine)"
        )

    plan = RescuePlan(
        lead_id=lead_id,
        risk=risk,
        generation_mode=generation_mode,
        root_cause_summary=str(payload["root_cause_summary"]),
        next_best_actions=[str(x) for x in payload["next_best_actions"]],
        objection_handling=str(payload["objection_handling"]),
        outreach_subject=str(payload["outreach_subject"]),
        outreach_draft=str(payload["outreach_draft"]),
    )

    if save_log:
        log_rescue_plan(
            db_path,
            lead_id=lead_id,
            risk_score=risk.risk_score,
            risk_level=risk.risk_level,
            generation_mode=generation_mode,
            root_cause_summary=plan.root_cause_summary,
            next_best_actions=plan.next_best_actions,
            outreach_subject=plan.outreach_subject,
            outreach_draft=plan.outreach_draft,
        )

    return plan
