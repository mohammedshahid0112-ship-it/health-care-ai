"""Pipeline Explorer, Feature 1 Explainable Scoring & Feature 3 Rescue Copilot UI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ACTIVE_STAGES, COMPLIANCE_STATUSES, PIPELINE_STAGES, REGIONS, Settings
from src.database.db import add_interaction, get_lead, list_interactions, list_rescue_logs, update_lead_fields
from src.services.analytics import build_enriched_leads_df
from src.services.rescue_copilot import assess_rescue_risk, generate_rescue_plan
from src.services.scoring import compute_rule_score
from src.ui.components import badge_html, format_currency, render_page_header, risk_badge_variant


def render_pipeline_view(db_path: Path, settings: Settings) -> None:
    """Render lead explorer with Explainable Rule vs ML scoring and Rescue Copilot."""
    render_page_header(
        "Pipeline, Explainable Scoring & Rescue Copilot",
        "Inspect Rule-Based vs. Trained ML scoring explanations and rescue stalled B2B opportunities.",
        badge_label="Features 1 & 3",
        badge_variant="rule",
    )

    df, ml_model = build_enriched_leads_df(db_path, stall_days_threshold=settings.stall_days_threshold)
    if df.empty:
        st.info("No leads in the database yet. Add a lead from the Intake tab.")
        return

    # Filter bar
    f1, f2, f3, f4 = st.columns(4)
    scope = f1.selectbox("Pipeline Scope", options=["Active Pipeline Only", "All Leads (Including Closed)"])
    region_filter = f2.selectbox("Region", options=["All"] + list(REGIONS))
    risk_filter = f3.selectbox("Rescue Risk", options=["All", "Critical", "At Risk", "Healthy"])
    search_query = f4.text_input("Search Organization / Contact", placeholder="Type name...")

    filtered = df.copy()
    if scope == "Active Pipeline Only":
        filtered = filtered[filtered["stage"].isin(ACTIVE_STAGES)]
    if region_filter != "All":
        filtered = filtered[filtered["region"] == region_filter]
    if risk_filter != "All":
        filtered = filtered[filtered["rescue_risk_level"] == risk_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[
            filtered["company_name"].str.lower().str.contains(q, na=False)
            | filtered["contact_name"].str.lower().str.contains(q, na=False)
        ]

    if filtered.empty:
        st.warning("No leads match the current filters.")
        return

    table_df = filtered[
        [
            "id",
            "company_name",
            "region",
            "therapeutic_area",
            "stage",
            "estimated_value",
            "rule_score",
            "rule_tier",
            "ml_probability",
            "rescue_risk_score",
            "rescue_risk_level",
            "assigned_rep_name",
        ]
    ].copy()
    table_df["estimated_value"] = table_df["estimated_value"].map(lambda v: f"${v:,.0f}")
    table_df["ml_probability"] = table_df["ml_probability"].map(
        lambda p: f"{p:.1%}" if pd.notna(p) else "Untrained"
    )
    table_df["assigned_rep_name"] = table_df["assigned_rep_name"].fillna("Unassigned")
    table_df = table_df.rename(
        columns={
            "id": "ID",
            "company_name": "Organization",
            "region": "Region",
            "therapeutic_area": "Therapeutic Area",
            "stage": "Stage",
            "estimated_value": "ACV",
            "rule_score": "Rule Score",
            "rule_tier": "Rule Tier",
            "ml_probability": "ML Win Prob",
            "rescue_risk_score": "Risk Score",
            "rescue_risk_level": "Risk Level",
            "assigned_rep_name": "Assigned Rep",
        }
    )
    st.dataframe(table_df, width="stretch", hide_index=True)

    lead_options = {
        f"#{int(row['id'])} — {row['company_name']} ({row['stage']} | {row['rescue_risk_level']})": int(row["id"])
        for _, row in filtered.iterrows()
    }
    selected_label = st.selectbox("Select Lead to Inspect", options=list(lead_options.keys()))
    selected_id = lead_options[selected_label]
    lead = get_lead(db_path, selected_id)
    if lead is None:
        st.error("Selected lead could not be loaded.")
        return

    risk = assess_rescue_risk(lead, stall_days_threshold=settings.stall_days_threshold)
    st.markdown(
        f"""
        <div class="pl-card">
            <strong>#{lead['id']} — {lead['company_name']}</strong> &nbsp;
            {badge_html(lead['stage'], 'neutral')} &nbsp;
            {badge_html(f"Risk: {risk.risk_level} ({risk.risk_score}/100)", risk_badge_variant(risk.risk_level))}<br/>
            <strong>Contact:</strong> {lead['contact_name']} ({lead['contact_role']}) &nbsp;|&nbsp;
            <strong>ACV:</strong> {format_currency(float(lead['estimated_value']))} &nbsp;|&nbsp;
            <strong>Rep:</strong> {lead.get('assigned_rep_name') or 'Unassigned'} &nbsp;|&nbsp;
            <strong>Last Contact:</strong> {lead['days_since_last_contact']} day(s) ago
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_score, tab_rescue, tab_edit = st.tabs(
        ["1. Explainable Scoring (Rule vs. ML)", "2. AI Opportunity Rescue Copilot", "3. Update Stage & Log Touchpoint"]
    )

    with tab_score:
        rule_res = compute_rule_score(lead)
        ml_res = ml_model.predict_lead(lead)

        st.info("How to read this: the Rule score is a business-fit checklist. The ML score is a probability learned from past closed deals. They measure different things, so a lead can fit well on paper and still be unlikely to close.")
        c_rule, c_ml = st.columns(2)
        with c_rule:
            st.markdown(
                f"### {badge_html('Deterministic Rule-Based Rubric', 'rule')} {rule_res.total_score}/100 ({rule_res.tier})",
                unsafe_allow_html=True,
            )
            st.caption("Transparent weighted B2B qualification rubric—not a trained ML model.")
            for fac in rule_res.factors:
                st.write(f"**{fac.factor}** — {fac.points}/{fac.max_points} pts")
                st.progress(min(1.0, fac.points / max(1, fac.max_points)))
                st.caption(fac.reason)

        with c_ml:
            if ml_res.is_trained and ml_res.conversion_probability is not None:
                st.markdown(
                    f"### {badge_html('Trained Scikit-learn Model', 'ml')} {ml_res.conversion_probability:.1%} ({ml_res.predicted_label})",
                    unsafe_allow_html=True,
                )
                st.caption(ml_res.status_message)
                st.progress(ml_res.conversion_probability)
                st.markdown("**Top Log-Odds Feature Drivers on This Lead:**")
                if ml_res.top_drivers:
                    for drv in ml_res.top_drivers:
                        sign = "+" if drv["impact"] > 0 else ""
                        emoji = "🟢" if drv["direction"] == "Positive" else "🔴"
                        st.write(f"{emoji} **{drv['feature']}**: `{sign}{drv['impact']}` ({drv['direction']})")
                else:
                    st.info("No dominant feature deviations recorded.")
            else:
                st.markdown(
                    f"### {badge_html('ML Prediction Unavailable', 'fallback')}",
                    unsafe_allow_html=True,
                )
                st.warning(ml_res.status_message)

    with tab_rescue:
        st.markdown(
            f"**Current Stall Risk:** {badge_html(f'{risk.risk_level} ({risk.risk_score}/100)', risk_badge_variant(risk.risk_level))}",
            unsafe_allow_html=True,
        )
        for trig in risk.triggers:
            st.write(f"- {trig}")

        if st.button("Generate Rescue Playbook", type="primary", key=f"rescue_btn_{selected_id}"):
            with st.spinner("Analyzing stall signals and building B2B rescue playbook..."):
                plan = generate_rescue_plan(db_path, selected_id, settings=settings, save_log=True)
            st.session_state[f"latest_rescue_plan_{selected_id}"] = plan
            st.toast("Rescue playbook generated and logged.", icon="🛟")

        plan = st.session_state.get(f"latest_rescue_plan_{selected_id}")
        if plan is not None:
            mode_variant = "llm" if plan.generation_mode.startswith("LLM API") else "fallback"
            st.markdown(
                f"**Generation Mode:** {badge_html(plan.generation_mode, mode_variant)}",
                unsafe_allow_html=True,
            )
            st.info(f"**Root Cause Diagnosis:** {plan.root_cause_summary}")
            st.markdown("**Recommended Next Best Actions:**")
            for idx, act in enumerate(plan.next_best_actions, start=1):
                st.write(f"{idx}. {act}")
            st.markdown(f"**Objection Handling Script:** {plan.objection_handling}")
            st.text_input("Outreach Subject", value=plan.outreach_subject, key=f"subj_{selected_id}")
            st.text_area("Compliant B2B Outreach Draft", value=plan.outreach_draft, height=190, key=f"draft_{selected_id}")

        past_logs = list_rescue_logs(db_path, lead_id=selected_id, limit=5)
        if past_logs:
            with st.expander(f"Saved Rescue History ({len(past_logs)})"):
                for entry in past_logs:
                    st.write(f"- `{entry['created_at']}` | **{entry['risk_level']} ({entry['risk_score']})** | {entry['generation_mode']}")

    with tab_edit:
        e1, e2, e3 = st.columns(3)
        new_stage = e1.selectbox(
            "Pipeline Stage",
            options=list(PIPELINE_STAGES),
            index=list(PIPELINE_STAGES).index(lead["stage"]),
            key=f"stage_{selected_id}",
        )
        new_comp = e2.selectbox(
            "Compliance Status",
            options=list(COMPLIANCE_STATUSES),
            index=list(COMPLIANCE_STATUSES).index(lead["compliance_status"]),
            key=f"comp_{selected_id}",
        )
        new_formulary = e3.checkbox(
            "Formulary Committee Engaged",
            value=bool(lead["formulary_committee_engaged"]),
            key=f"form_{selected_id}",
        )
        new_blocker = st.text_input(
            "Blocker Tag (clear to resolve)",
            value=str(lead.get("blocker_tag") or ""),
            key=f"blk_{selected_id}",
        )
        touch_summary = st.text_input(
            "Log New Interaction (resets days since last contact to 0)",
            placeholder="e.g., Sent 2-8C stability dossier and scheduled QA review call.",
            key=f"touch_{selected_id}",
        )

        if st.button("Save Lead Updates", type="primary", key=f"save_edit_{selected_id}"):
            try:
                update_lead_fields(
                    db_path,
                    selected_id,
                    {
                        "stage": new_stage,
                        "compliance_status": new_comp,
                        "formulary_committee_engaged": new_formulary,
                        "blocker_tag": new_blocker.strip(),
                    },
                )
                if touch_summary.strip():
                    add_interaction(
                        db_path,
                        selected_id,
                        "Rescue Outreach",
                        touch_summary.strip(),
                        sentiment="Positive",
                        days_ago=0,
                    )
                st.toast(f"Updated Lead #{selected_id}.", icon="✅")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        interactions = list_interactions(db_path, selected_id)
        if interactions:
            st.markdown("**Interaction Timeline**")
            for item in interactions:
                st.write(f"- **{item['days_ago']}d ago** · `{item['interaction_type']}` ({item['sentiment']}): {item['summary']}")
