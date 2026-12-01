"""Feature 5 UI: Predictive Analytics Dashboard."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.services.analytics import compute_dashboard_snapshot
from src.ui.components import badge_html, format_currency


def render_dashboard_view(db_path: Path, stall_days_threshold: int) -> None:
    """Render live pipeline KPIs, ML transparency metrics, and predictive forecasts."""
    st.markdown(
        """
        <section class="pl-dashboard-hero">
            <div class="pl-dashboard-eyebrow">PharmaLead Intelligence · B2B Pipeline</div>
            <h1>Make every opportunity count.</h1>
            <p>See what is moving, spot risk early, and focus your team on the next best action.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    action_col, pipeline_col, _ = st.columns([1.2, 1.35, 3.45])
    action_col.button(
        "Add a new lead",
        type="primary",
        use_container_width=True,
        key="dashboard_add_lead",
        on_click=_navigate_to_page,
        args=("New B2B Lead Intake",),
    )
    pipeline_col.button(
        "View pipeline",
        use_container_width=True,
        key="dashboard_view_pipeline",
        on_click=_navigate_to_page,
        args=("Pipeline, Scoring & Rescue Copilot",),
    )

    try:
        snapshot = compute_dashboard_snapshot(db_path, stall_days_threshold=stall_days_threshold)
    except Exception as exc:
        st.error(f"Unable to load analytics snapshot: {exc}")
        return

    kpis = snapshot["kpis"]
    model_status = snapshot["model_status"]

    st.markdown('<div class="pl-dashboard-section">Pipeline snapshot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pl-dashboard-caption">A live view of activity, forecast, and account risk.</div>',
        unsafe_allow_html=True,
    )
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Active B2B Leads", kpis["total_active_leads"])
    col2.metric("Gross Active Pipeline", format_currency(kpis["total_active_pipeline_value"]))
    col3.metric(
        "ML-Weighted Forecast",
        format_currency(kpis["ml_weighted_forecast_value"]),
        help="Sum of (Estimated ACV x Scikit-learn Conversion Probability) for active leads.",
    )
    col4.metric(
        "Revenue at Risk",
        format_currency(kpis["revenue_at_risk"]),
        delta=f"{kpis['at_risk_count']} stalled/at-risk",
        delta_color="inverse",
    )
    win_rate_str = f"{kpis['historical_win_rate']:.1%}" if kpis["historical_win_rate"] is not None else "N/A"
    col5.metric("Historical Win Rate", win_rate_str)

    # Honest ML Model Status & Metrics Banner
    if model_status["is_trained"]:
        m = model_status["metrics"]
        roc_str = f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "N/A"
        st.markdown(
            f"""
            <div class="pl-card">
                {badge_html("Trained Scikit-learn Model", "ml")}
                &nbsp;<strong>{m.get('algorithm', 'LogisticRegression')}</strong> —
                Trained on <strong>{m.get('total_closed', 0)}</strong> historical closed B2B leads
                ({m.get('won_count', 0)} Won / {m.get('lost_count', 0)} Lost).
                Holdout Split (n={m.get('test_size', 0)}):
                <strong>Accuracy:</strong> {m.get('accuracy', 0):.1%} |
                <strong>Precision:</strong> {m.get('precision', 0):.1%} |
                <strong>Recall:</strong> {m.get('recall', 0):.1%} |
                <strong>ROC-AUC:</strong> {roc_str}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning(f"Predictive ML Model Status: {model_status['status_message']}")

    st.markdown('<div class="pl-dashboard-section">Forecast & performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pl-dashboard-caption">Compare close-window forecasts, stage value, and territory health.</div>',
        unsafe_allow_html=True,
    )
    left_col, right_col = st.columns(2)

    with left_col:
        with st.container(border=True):
            st.subheader("30 / 60 / 90-Day Pipeline Forecast")
            horizon_df = snapshot["horizon_forecast_df"]
            if not horizon_df.empty:
                melt_cols = ["gross_value"] + (["ml_weighted_value"] if model_status["is_trained"] else [])
                melted = horizon_df.melt(
                    id_vars=["horizon", "lead_count"],
                    value_vars=melt_cols,
                    var_name="Forecast Type",
                    value_name="Value ($)",
                )
                melted["Forecast Type"] = melted["Forecast Type"].replace(
                    {"gross_value": "Gross Pipeline", "ml_weighted_value": "ML-Weighted Expected"}
                )
                chart = (
                    alt.Chart(melted)
                    .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7, opacity=0.92)
                    .encode(
                        x=alt.X(
                            "horizon:N",
                            title=None,
                            sort=None,
                            axis=alt.Axis(labelAngle=0, labelLimit=175),
                        ),
                        y=alt.Y(
                            "Value ($):Q",
                            title=None,
                            axis=alt.Axis(format="$,.2s"),
                        ),
                        color=alt.Color(
                            "Forecast Type:N",
                            scale=alt.Scale(
                                domain=["Gross Pipeline", "ML-Weighted Expected"],
                                range=["#93c5fd", "#0e7490"],
                            ),
                        ),
                        xOffset="Forecast Type:N",
                        tooltip=[
                            "horizon",
                            "Forecast Type",
                            alt.Tooltip("Value ($):Q", format="$,.0f"),
                            "lead_count",
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(_style_chart(chart), width="stretch")
            else:
                st.info("No active pipeline leads available to forecast.")

    with right_col:
        with st.container(border=True):
            st.subheader("Pipeline Stage Funnel")
            funnel_df = snapshot["stage_funnel_df"]
            if not funnel_df.empty:
                chart = (
                    alt.Chart(funnel_df)
                    .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7, size=34, opacity=0.92)
                    .encode(
                        x=alt.X(
                            "stage:N",
                            title=None,
                            sort=None,
                            axis=alt.Axis(labelAngle=-20, labelLimit=135),
                        ),
                        y=alt.Y(
                            "total_value:Q",
                            title=None,
                            axis=alt.Axis(format="$,.2s"),
                        ),
                        color=alt.Color(
                            "stage:N",
                            scale=alt.Scale(
                                domain=[
                                    "New",
                                    "Qualified",
                                    "Formulary Review",
                                    "Contract Negotiation",
                                    "Closed-Won",
                                    "Closed-Lost",
                                ],
                                range=[
                                    "#94a3b8",
                                    "#60a5fa",
                                    "#2dd4bf",
                                    "#0e7490",
                                    "#22c55e",
                                    "#fb7185",
                                ],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            "stage",
                            "lead_count",
                            alt.Tooltip("total_value:Q", format="$,.0f"),
                            alt.Tooltip("avg_rule_score:Q", format=".1f"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(_style_chart(chart), width="stretch")
            else:
                st.info("No pipeline stage records found.")

    reg_col, rep_col = st.columns(2)

    with reg_col:
        with st.container(border=True):
            st.subheader("Territory Pipeline vs. Revenue at Risk")
            reg_df = snapshot["region_summary_df"]
            if not reg_df.empty:
                reg_melt = reg_df.melt(
                    id_vars=["region", "active_leads"],
                    value_vars=["pipeline_value", "at_risk_value"],
                    var_name="Metric",
                    value_name="Amount ($)",
                )
                reg_melt["Metric"] = reg_melt["Metric"].replace(
                    {"pipeline_value": "Active Pipeline", "at_risk_value": "At-Risk Revenue"}
                )
                chart = (
                    alt.Chart(reg_melt)
                    .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7, opacity=0.92)
                    .encode(
                        x=alt.X("region:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Amount ($):Q", title=None, axis=alt.Axis(format="$,.2s")),
                        color=alt.Color(
                            "Metric:N",
                            scale=alt.Scale(
                                domain=["Active Pipeline", "At-Risk Revenue"],
                                range=["#0e7490", "#fb7185"],
                            ),
                        ),
                        xOffset="Metric:N",
                        tooltip=[
                            "region",
                            "Metric",
                            alt.Tooltip("Amount ($):Q", format="$,.0f"),
                            "active_leads",
                        ],
                    )
                    .properties(height=260)
                )
                st.altair_chart(_style_chart(chart), width="stretch")
            else:
                st.info("No active regional leads to chart.")

    with rep_col:
        with st.container(border=True):
            st.subheader("Rep Capacity Utilization")
            rep_df = snapshot["rep_workload_df"]
            if not rep_df.empty:
                display_reps = rep_df[
                    ["name", "region", "active_lead_count", "max_capacity", "utilization_pct", "active_pipeline_value"]
                ].rename(
                    columns={
                        "name": "Representative",
                        "region": "Territory",
                        "active_lead_count": "Active Leads",
                        "max_capacity": "Capacity",
                        "utilization_pct": "Utilization %",
                        "active_pipeline_value": "Active Pipeline ($)",
                    }
                )
                st.dataframe(display_reps, width="stretch", hide_index=True)
            else:
                st.info("No sales representatives configured.")

    with st.container(border=True):
        st.subheader("Therapeutic Area Breakdown (Active Pipeline)")
        ta_df = snapshot["therapeutic_summary_df"]
        if not ta_df.empty:
            formatted_ta = ta_df.copy()
            formatted_ta["pipeline_value"] = formatted_ta["pipeline_value"].map(lambda v: f"${v:,.0f}")
            if "avg_ml_probability" in formatted_ta.columns:
                formatted_ta["avg_ml_probability"] = formatted_ta["avg_ml_probability"].map(
                    lambda p: f"{p:.1%}" if pd.notna(p) else "Untrained"
                )
            formatted_ta = formatted_ta.rename(
                columns={
                    "therapeutic_area": "Therapeutic Area",
                    "active_leads": "Active Leads",
                    "pipeline_value": "Pipeline Value",
                    "avg_ml_probability": "Avg ML Win Prob",
                }
            )
            st.dataframe(formatted_ta, width="stretch", hide_index=True)


def _style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply the shared dashboard chart typography, grid, and legend styling."""
    return (
        chart.configure(background="#ffffff")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#526174",
            titleColor="#64748b",
            gridColor="#e8eef5",
            domain=False,
            tickColor="#e8eef5",
            labelFont="Inter",
            titleFont="Inter",
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight=500,
            gridOpacity=0.75,
            labelPadding=8,
        )
        .configure_axisX(grid=False)
        .configure_legend(
            orient="top",
            direction="horizontal",
            title=None,
            labelColor="#475569",
            labelFont="Inter",
            labelFontSize=11,
            symbolSize=100,
            padding=8,
        )
    )


def _navigate_to_page(page_name: str) -> None:
    """Switch the sidebar workspace from a dashboard quick action."""
    st.session_state["workspace_page"] = page_name
