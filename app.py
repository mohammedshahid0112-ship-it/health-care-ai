"""PharmaLead AI — Streamlit Enterprise Application Entry Point."""

from __future__ import annotations

import streamlit as st

from src.config import ACTIVE_STAGES, get_settings
from src.database.db import list_leads
from src.database.seed import seed_database_if_empty
from src.ui.components import badge_html, inject_enterprise_css, inject_hubspot_chat_widget
from src.ui.dashboard_view import render_dashboard_view
from src.ui.duplicates_view import render_duplicates_view
from src.ui.intake_view import render_intake_view
from src.ui.pipeline_view import render_pipeline_view
from src.ui.territory_view import render_territory_view

NAV_PAGES: tuple[str, ...] = (
    "Predictive Analytics Dashboard",
    "Pipeline, Scoring & Rescue Copilot",
    "New B2B Lead Intake",
    "Territory & Workload Assignment",
    "Smart Duplicate Detection",
)


def main() -> None:
    st.set_page_config(
        page_title="PharmaLead AI",
        page_icon="💊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_enterprise_css()
    inject_hubspot_chat_widget()

    settings = get_settings()
    try:
        seed_database_if_empty(settings.db_path)
    except Exception as exc:
        st.error(f"Database initialization error: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown("## 💊 PharmaLead AI")
        st.caption("B2B Pharmaceutical Lead Intelligence & Opportunity Acceleration")

        page = st.radio(
            "Workspace",
            options=list(NAV_PAGES),
            label_visibility="collapsed",
            key="workspace_page",
        )

        st.divider()
        leads = list_leads(settings.db_path, include_merged=False)
        active_count = sum(1 for lead in leads if lead["stage"] in ACTIVE_STAGES)
        unassigned_count = sum(
            1 for lead in leads if lead["stage"] in ACTIVE_STAGES and lead.get("assigned_rep_id") is None
        )
        st.metric("Active B2B Leads", active_count)
        st.metric("Unassigned Active", unassigned_count)

        st.divider()
        if settings.llm_enabled:
            st.markdown(
                f"Copilot Mode: {badge_html(f'LLM API ({settings.llm_provider})', 'llm')}",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"Copilot Mode: {badge_html('Local Rule-Based Copilot', 'fallback')}",
                unsafe_allow_html=True,
            )
        st.caption("Synthetic B2B data only. Zero patient / PHI data.")

        with st.expander("Demo Reset"):
            confirm_reset = st.checkbox("Confirm reset to synthetic seed data")
            if st.button("Reset SQLite Demo Database", disabled=not confirm_reset):
                if settings.db_path.exists():
                    settings.db_path.unlink()
                seed_database_if_empty(settings.db_path)
                st.session_state.clear()
                st.toast("Demo database reset cleanly.", icon="🔄")
                st.rerun()

    if page == "Predictive Analytics Dashboard":
        render_dashboard_view(settings.db_path, stall_days_threshold=settings.stall_days_threshold)
    elif page == "Pipeline, Scoring & Rescue Copilot":
        render_pipeline_view(settings.db_path, settings=settings)
    elif page == "New B2B Lead Intake":
        render_intake_view(settings.db_path, duplicate_threshold=settings.duplicate_threshold)
    elif page == "Territory & Workload Assignment":
        render_territory_view(settings.db_path)
    elif page == "Smart Duplicate Detection":
        render_duplicates_view(settings.db_path, default_threshold=settings.duplicate_threshold)


if __name__ == "__main__":
    main()
