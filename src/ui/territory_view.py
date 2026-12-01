"""Feature 2 UI: Territory & Workload Assignment Console."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ACTIVE_STAGES
from src.database.db import list_assignment_logs, list_leads, list_reps_with_load, update_rep_availability
from src.services.assignment import (
    assign_lead_intelligently,
    auto_assign_unassigned_leads,
    recommend_reps_for_lead,
)
from src.ui.components import format_currency, render_page_header


def render_territory_view(db_path: Path) -> None:
    """Render rep capacity monitoring, auto-routing, manual overrides, and audit logs."""
    render_page_header(
        "Territory & Workload Assignment",
        "Balance regional coverage, therapeutic specialization, cold-chain certification, and rep capacity.",
        badge_label="Feature 2",
        badge_variant="healthy",
    )

    reps = list_reps_with_load(db_path)
    leads = list_leads(db_path, include_merged=False)
    active_leads = [lead for lead in leads if lead["stage"] in ACTIVE_STAGES]
    unassigned = [lead for lead in active_leads if lead.get("assigned_rep_id") is None]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sales Representatives", len(reps))
    m2.metric("Available Reps", sum(1 for r in reps if bool(r["is_available"])))
    m3.metric("Unassigned Active Leads", len(unassigned))
    m4.metric(
        "Over-Capacity Reps",
        sum(1 for r in reps if int(r["active_lead_count"]) >= int(r["max_capacity"])),
    )

    if unassigned:
        st.warning(f"{len(unassigned)} active lead(s) currently await territory assignment.")
        if st.button("Auto-Assign All Unassigned Leads", type="primary"):
            try:
                results = auto_assign_unassigned_leads(db_path)
                st.toast(f"Assigned {len(results)} lead(s).", icon="📍")
                for res in results:
                    st.success(
                        f"Lead #{res.lead_id} -> **{res.assigned_rep_name}** ({res.territory}) | "
                        f"Fit {res.fit_score}/100 | Load {res.rep_load_before} -> {res.rep_load_after}/{res.rep_capacity}"
                    )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    else:
        st.success("All active pipeline leads are currently assigned to territory representatives.")

    st.subheader("Sales Representative Capacity & Availability")
    rep_rows = []
    for rep in reps:
        load = int(rep["active_lead_count"])
        cap = int(rep["max_capacity"])
        rep_rows.append(
            {
                "ID": rep["id"],
                "Representative": rep["name"],
                "Region": rep["region"],
                "Primary Specialty": rep["primary_therapeutic_area"],
                "Secondary Specialty": rep["secondary_therapeutic_area"],
                "Cold-Chain Cert": "Yes" if rep["cold_chain_certified"] else "No",
                "Active / Cap": f"{load} / {cap}",
                "Utilization": f"{(load / max(1, cap)) * 100:.0f}%",
                "Active Pipeline": format_currency(float(rep["active_pipeline_value"])),
                "Available": "Available" if rep["is_available"] else "Unavailable",
            }
        )
    st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Interactive Lead Routing & Override")
        if active_leads:
            lead_map = {
                f"#{l['id']} — {l['company_name']} ({l['region']} | {l['therapeutic_area']})": l
                for l in active_leads
            }
            chosen_label = st.selectbox("Select Active Lead to Route", options=list(lead_map.keys()))
            chosen_lead = lead_map[chosen_label]
            ranked = recommend_reps_for_lead(db_path, chosen_lead)

            if ranked:
                st.caption(
                    f"Cold-Chain Required: **{'Yes' if chosen_lead['cold_chain_required'] else 'No'}** | "
                    f"Current Owner: **{chosen_lead.get('assigned_rep_name') or 'Unassigned'}**"
                )
                rec_df = pd.DataFrame(
                    [
                        {
                            "Rep": item["rep"]["name"],
                            "Region": item["rep"]["region"],
                            "Fit Score": item["fit_score"],
                            "Load": f"{item['rep']['active_lead_count']}/{item['rep']['max_capacity']}",
                            "Rationale": item["rationale"],
                        }
                        for item in ranked[:4]
                    ]
                )
                st.dataframe(rec_df, width="stretch", hide_index=True)

                b_auto, b_man = st.columns(2)
                if b_auto.button("Assign Top Recommended Rep", type="primary"):
                    res = assign_lead_intelligently(db_path, int(chosen_lead["id"]))
                    st.toast(f"Assigned to {res.assigned_rep_name}", icon="✅")
                    st.rerun()

                rep_override_map = {f"{r['name']} ({r['region']})": int(r["id"]) for r in reps}
                override_label = b_man.selectbox("Or Manual Override Rep", options=list(rep_override_map.keys()))
                if b_man.button("Apply Manual Override"):
                    res = assign_lead_intelligently(
                        db_path, int(chosen_lead["id"]), override_rep_id=rep_override_map[override_label]
                    )
                    st.toast(f"Manually assigned to {res.assigned_rep_name}", icon="✅")
                    st.rerun()
            else:
                st.error("No available representatives to route this lead.")

    with right_col:
        st.subheader("Update Rep Availability & Capacity")
        if reps:
            rep_select = {f"{r['name']} ({r['region']})": r for r in reps}
            chosen_rep_label = st.selectbox("Select Representative", options=list(rep_select.keys()))
            chosen_rep = rep_select[chosen_rep_label]
            new_avail = st.checkbox("Rep Available for New Leads", value=bool(chosen_rep["is_available"]))
            new_cap = st.slider("Max Active Lead Capacity", min_value=2, max_value=15, value=int(chosen_rep["max_capacity"]))
            if st.button("Save Rep Roster Settings"):
                update_rep_availability(db_path, int(chosen_rep["id"]), is_available=new_avail, max_capacity=new_cap)
                st.toast(f"Updated settings for {chosen_rep['name']}.", icon="✅")
                st.rerun()

    st.subheader("Territory Assignment Audit Log")
    logs = list_assignment_logs(db_path, limit=25)
    if logs:
        log_df = pd.DataFrame(logs)[
            ["created_at", "lead_id", "company_name", "rep_name", "territory", "fit_score", "rationale"]
        ].rename(
            columns={
                "created_at": "Timestamp (UTC)",
                "lead_id": "Lead ID",
                "company_name": "Organization",
                "rep_name": "Assigned Rep",
                "territory": "Territory",
                "fit_score": "Fit Score",
                "rationale": "Routing Rationale",
            }
        )
        st.dataframe(log_df, width="stretch", hide_index=True)
    else:
        st.info("No assignment events logged yet.")
