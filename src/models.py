"""Shared data contracts and validation helpers for PharmaLead AI.

All modules communicate using these dataclasses and validation functions so
the 3-person team can develop and test features independently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config import (
    ACCOUNT_TYPES,
    COMPLIANCE_STATUSES,
    LEAD_SOURCES,
    PIPELINE_STAGES,
    REGIONS,
    THERAPEUTIC_AREAS,
)

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
LEGAL_SUFFIXES = (
    "incorporated",
    "inc",
    "llc",
    "ltd",
    "limited",
    "corp",
    "corporation",
    "co",
    "plc",
    "lp",
    "group",
    "holdings",
)


def normalize_company_name(name: str) -> str:
    """Normalize a B2B organization name for duplicate comparison."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    tokens = [tok for tok in cleaned.split() if tok not in LEGAL_SUFFIXES]
    return " ".join(tokens).strip()


def normalize_phone(phone: str) -> str:
    """Strip non-digit characters and keep the last 10 digits when available."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) > 10:
        return digits[-10:]
    return digits


def normalize_email(email: str) -> str:
    """Return lowercase stripped corporate email."""
    return (email or "").strip().lower()


@dataclass
class LeadInput:
    """Validated payload for creating or updating a B2B pharmaceutical lead."""

    company_name: str
    contact_name: str
    contact_role: str
    email: str
    phone: str
    account_type: str
    therapeutic_area: str
    region: str
    city: str
    state: str
    estimated_value: float
    stage: str = "New"
    lead_source: str = "Inbound Portal"
    compliance_status: str = "Pending Audit"
    cold_chain_required: bool = False
    formulary_committee_engaged: bool = False
    engagement_count: int = 1
    days_since_last_contact: int = 0
    notes: str = ""
    blocker_tag: str = ""


@dataclass
class ScoreFactor:
    """Single human-readable explanation line for a rule-based lead score."""

    factor: str
    points: int
    max_points: int
    reason: str


@dataclass
class RuleScoreResult:
    """Deterministic, auditable rule-based lead score (0-100)."""

    total_score: int
    tier: str
    factors: list[ScoreFactor] = field(default_factory=list)
    scoring_method: str = "Rule-Based Heuristic Rubric"


@dataclass
class MLPredictionResult:
    """Result from the Scikit-learn conversion probability classifier."""

    is_trained: bool
    conversion_probability: float | None
    predicted_label: str
    status_message: str
    top_drivers: list[dict[str, Any]] = field(default_factory=list)
    model_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DuplicateMatch:
    """Candidate duplicate pair detected against existing SQLite leads."""

    existing_lead_id: int
    existing_company_name: str
    existing_contact_name: str
    existing_email: str
    existing_stage: str
    similarity_score: float
    confidence_label: str
    matched_fields: list[str]


@dataclass
class AssignmentResult:
    """Output of intelligent territory and workload routing."""

    lead_id: int
    assigned_rep_id: int
    assigned_rep_name: str
    territory: str
    rationale: str
    fit_score: float
    rep_load_before: int
    rep_load_after: int
    rep_capacity: int


@dataclass
class RescueRisk:
    """Deterministic stall and opportunity risk assessment."""

    lead_id: int
    risk_score: int
    risk_level: str
    triggers: list[str]


@dataclass
class RescuePlan:
    """Actionable rescue playbook returned by the Opportunity Rescue Copilot."""

    lead_id: int
    risk: RescueRisk
    generation_mode: str  # "LLM API (...)" or "Offline Rule-Based Fallback"
    root_cause_summary: str
    next_best_actions: list[str]
    objection_handling: str
    outreach_subject: str
    outreach_draft: str


def validate_lead_input(payload: LeadInput) -> list[str]:
    """Validate a B2B pharmaceutical lead payload and return user-friendly errors."""
    errors: list[str] = []

    if not payload.company_name or len(payload.company_name.strip()) < 2:
        errors.append("Organization / company name must be at least 2 characters.")
    if not payload.contact_name or len(payload.contact_name.strip()) < 2:
        errors.append("Primary contact name must be at least 2 characters.")
    if not payload.contact_role or len(payload.contact_role.strip()) < 2:
        errors.append("Contact role/title is required (e.g., Chief Pharmacy Officer).")

    email_clean = normalize_email(payload.email)
    if not EMAIL_PATTERN.match(email_clean):
        errors.append("Please enter a valid business email address.")

    phone_digits = normalize_phone(payload.phone)
    if len(phone_digits) < 7:
        errors.append("Please enter a valid phone number with at least 7 digits.")

    if payload.account_type not in ACCOUNT_TYPES:
        errors.append(f"Account type must be one of: {', '.join(ACCOUNT_TYPES)}.")
    if payload.therapeutic_area not in THERAPEUTIC_AREAS:
        errors.append(f"Therapeutic area must be one of: {', '.join(THERAPEUTIC_AREAS)}.")
    if payload.region not in REGIONS:
        errors.append(f"Region must be one of: {', '.join(REGIONS)}.")
    if payload.stage not in PIPELINE_STAGES:
        errors.append(f"Pipeline stage must be one of: {', '.join(PIPELINE_STAGES)}.")
    if payload.compliance_status not in COMPLIANCE_STATUSES:
        errors.append(f"Compliance status must be one of: {', '.join(COMPLIANCE_STATUSES)}.")
    if payload.lead_source not in LEAD_SOURCES:
        errors.append(f"Lead source must be one of: {', '.join(LEAD_SOURCES)}.")

    if not payload.city.strip() or not payload.state.strip():
        errors.append("City and State are required for territory routing.")

    if payload.estimated_value <= 0:
        errors.append("Estimated annual contract value must be greater than $0.")
    elif payload.estimated_value > 100_000_000:
        errors.append("Estimated annual contract value exceeds realistic limit ($100M).")

    if payload.engagement_count < 0:
        errors.append("Engagement count cannot be negative.")
    if payload.days_since_last_contact < 0:
        errors.append("Days since last contact cannot be negative.")

    return errors
