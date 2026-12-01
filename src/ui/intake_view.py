"""Lead Intake UI with Pre-Save Duplicate Detection, Auto-Scoring & Auto-Routing."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import (
    ACCOUNT_TYPES,
    ACTIVE_STAGES,
    COMPLIANCE_STATUSES,
    LEAD_SOURCES,
    REGIONS,
    THERAPEUTIC_AREAS,
)
from src.database.db import create_lead
from src.models import LeadInput, validate_lead_input
from src.services.assignment import assign_lead_intelligently
from src.services.deduplication import find_duplicates_for_candidate
from src.services.scoring import compute_rule_score, train_model_from_db
from src.ui.components import badge_html, format_currency, render_page_header


def render_intake_view(db_path: Path, duplicate_threshold: float) -> None:
    """Render validated B2B pharmaceutical lead intake with duplicate guardrails."""
    render_page_header(
        "New B2B Lead Intake",
        "Validate corporate pharma accounts, intercept duplicates pre-save, score transparently, and auto-route.",
        badge_label="Duplicate Guard Active",
        badge_variant="healthy",
    )

    if "pending_intake_payload" not in st.session_state:
        st.session_state["pending_intake_payload"] = None
    if "pending_intake_matches" not in st.session_state:
        st.session_state["pending_intake_matches"] = []

    with st.form("lead_intake_form", clear_on_submit=False):
        st.markdown("#### 1. B2B Organization & Stakeholder (Zero Patient Data)")
        c1, c2, c3 = st.columns(3)
        company_name = c1.text_input("Organization Name *", placeholder="e.g., Beacon Oncology Health System")
        contact_name = c2.text_input("Primary Contact Name *", placeholder="e.g., Dr. Elena Morales")
        contact_role = c3.text_input("Contact Role / Title *", placeholder="e.g., Chief Pharmacy Officer")

        c4, c5, c6 = st.columns(3)
        email = c4.text_input("Business Email *", placeholder="e.morales@beacon-health.example-pharma.test")
        phone = c5.text_input("Business Phone *", placeholder="617-555-0194")
        account_type = c6.selectbox("Account Type *", options=list(ACCOUNT_TYPES))

        st.markdown("#### 2. Therapeutic Scope, Compliance & Territory")
        t1, t2, t3, t4 = st.columns(4)
        therapeutic_area = t1.selectbox("Therapeutic Area *", options=list(THERAPEUTIC_AREAS))
        region = t2.selectbox("Region *", options=list(REGIONS))
        city = t3.text_input("City *", placeholder="Boston")
        state = t4.text_input("State (2-letter) *", max_chars=2, placeholder="MA")

        p1, p2, p3, p4 = st.columns(4)
        estimated_value = p1.number_input("Estimated ACV ($) *", min_value=1000.0, max_value=50_000_000.0, value=250_000.0, step=10_000.0)
        stage = p2.selectbox("Initial Stage", options=list(ACTIVE_STAGES))
        compliance_status = p3.selectbox("Compliance Status", options=list(COMPLIANCE_STATUSES))
        lead_source = p4.selectbox("Lead Source", options=list(LEAD_SOURCES))

        f1, f2, f3, f4 = st.columns(4)
        cold_chain_required = f1.checkbox("Requires Cold-Chain Logistics", value=True)
        formulary_engaged = f2.checkbox("Formulary / P&T Committee Engaged", value=False)
        engagement_count = f3.number_input("Initial Touchpoints", min_value=0, max_value=50, value=2)
        auto_assign = f4.checkbox("Auto-Assign to Best Territory Rep", value=True)

        notes = st.text_area("Discovery Notes", placeholder="Capture procurement timeline, cold-chain SLAs, or P&T requirements...")
        blocker_tag = st.text_input("Optional Blocker Tag", placeholder="e.g., Cold-Chain Audit Pending (leave blank if none)")

        submitted = st.form_submit_button("Validate, Check Duplicates & Save Lead", type="primary")

    if submitted:
        payload = LeadInput(
            company_name=company_name,
            contact_name=contact_name,
            contact_role=contact_role,
            email=email,
            phone=phone,
            account_type=account_type,
            therapeutic_area=therapeutic_area,
            region=region,
            city=city,
            state=state,
            estimated_value=float(estimated_value),
            stage=stage,
            lead_source=lead_source,
            compliance_status=compliance_status,
            cold_chain_required=cold_chain_required,
            formulary_committee_engaged=formulary_engaged,
            engagement_count=int(engagement_count),
            days_since_last_contact=0,
            notes=notes,
            blocker_tag=blocker_tag,
        )
        errors = validate_lead_input(payload)
        if errors:
            for err in errors:
                st.error(err)
            st.session_state["pending_intake_payload"] = None
            st.session_state["pending_intake_matches"] = []
        else:
            matches = find_duplicates_for_candidate(
                db_path,
                {
                    "company_name": payload.company_name,
                    "contact_name": payload.contact_name,
                    "email": payload.email,
                    "phone": payload.phone,
                    "city": payload.city,
                    "state": payload.state,
                },
                threshold=duplicate_threshold,
            )
            if matches:
                st.session_state["pending_intake_payload"] = (payload, auto_assign)
                st.session_state["pending_intake_matches"] = matches
            else:
                _commit_new_lead(db_path, payload, auto_assign=auto_assign)
                st.session_state["pending_intake_payload"] = None
                st.session_state["pending_intake_matches"] = []

    pending = st.session_state.get("pending_intake_payload")
    matches = st.session_state.get("pending_intake_matches", [])
    if pending is not None and matches:
        pending_payload, pending_auto_assign = pending
        st.warning(
            f"Smart Duplicate Detection found {len(matches)} probable match(es) in SQLite. "
            "Review below before creating a duplicate account."
        )
        for match in matches[:3]:
            st.markdown(
                f"""
                <div class="pl-card">
                    <strong>Lead #{match.existing_lead_id}: {match.existing_company_name}</strong>
                    &nbsp;{badge_html(f'{match.similarity_score:.0%} Match — {match.confidence_label}', 'risk')}<br/>
                    Contact: {match.existing_contact_name} ({match.existing_email}) | Stage: {match.existing_stage}<br/>
                    Matched Signals: <code>{', '.join(match.matched_fields)}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        b1, b2 = st.columns(2)
        if b1.button("Save Anyway as Separate Account", type="primary"):
            _commit_new_lead(db_path, pending_payload, auto_assign=pending_auto_assign)
            st.session_state["pending_intake_payload"] = None
            st.session_state["pending_intake_matches"] = []
        if b2.button("Cancel Intake (Avoid Duplicate)"):
            st.session_state["pending_intake_payload"] = None
            st.session_state["pending_intake_matches"] = []
            st.info("Lead intake cancelled. Use the Duplicate Review Queue to inspect existing accounts.")


def _commit_new_lead(db_path: Path, payload: LeadInput, *, auto_assign: bool) -> None:
    """Persist validated lead, compute Rule + ML scores, and optionally auto-assign."""
    try:
        lead_id = create_lead(db_path, payload)
    except ValueError as exc:
        st.error(f"Could not create lead: {exc}")
        return

    assignment_msg = "Left unassigned (manual routing selected)."
    if auto_assign:
        try:
            assign_res = assign_lead_intelligently(db_path, lead_id)
            assignment_msg = (
                f"Assigned to **{assign_res.assigned_rep_name}** ({assign_res.territory}) — "
                f"Fit {assign_res.fit_score}/100 ({assign_res.rationale})."
            )
        except ValueError as exc:
            assignment_msg = f"Saved unassigned ({exc})."

    lead_dict = {
        "account_type": payload.account_type,
        "therapeutic_area": payload.therapeutic_area,
        "region": payload.region,
        "lead_source": payload.lead_source,
        "compliance_status": payload.compliance_status,
        "estimated_value": payload.estimated_value,
        "cold_chain_required": payload.cold_chain_required,
        "formulary_committee_engaged": payload.formulary_committee_engaged,
        "engagement_count": payload.engagement_count,
        "days_since_last_contact": payload.days_since_last_contact,
        "stage": payload.stage,
    }
    rule_res = compute_rule_score(lead_dict)
    ml_model = train_model_from_db(db_path)
    ml_res = ml_model.predict_lead(lead_dict)

    st.toast(f"Saved Lead #{lead_id}: {payload.company_name}", icon="✅")
    st.success(
        f"Created **Lead #{lead_id} — {payload.company_name}** ({format_currency(payload.estimated_value)} ACV). "
        f"{assignment_msg}"
    )

    s1, s2 = st.columns(2)
    s1.info(f"**Rule-Based Fit Score:** {rule_res.total_score}/100 ({rule_res.tier})")
    if ml_res.is_trained and ml_res.conversion_probability is not None:
        s2.info(f"**Trained ML Win Probability:** {ml_res.conversion_probability:.1%} ({ml_res.predicted_label})")
    else:
        s2.warning(f"**ML Prediction:** {ml_res.status_message}")
