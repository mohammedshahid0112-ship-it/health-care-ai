"""Shared enterprise UI styling, badges, and formatting helpers."""

from __future__ import annotations

import html
import streamlit as st
import streamlit.components.v1 as components


def inject_hubspot_chat_widget() -> None:
    """Load the HubSpot widget once into the parent page so it can float globally."""
    components.html(
        """
        <script>
        (() => {
            const parentDocument = window.parent.document;
            if (parentDocument.getElementById("hs-script-loader")) return;

            const script = parentDocument.createElement("script");
            script.type = "text/javascript";
            script.id = "hs-script-loader";
            script.async = true;
            script.defer = true;
            script.src = "https://js-na2.hs-scripts.com/248191568.js";
            parentDocument.body.appendChild(script);
        })();
        </script>
        """,
        height=0,
    )


def inject_enterprise_css() -> None:
    """Apply clean enterprise medical-tech styling across all Streamlit views."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .pl-header {
            background: linear-gradient(135deg, #0f2942 0%, #164e63 100%);
            color: #ffffff;
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 41, 66, 0.12);
        }
        .pl-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #ffffff;
        }
        .pl-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #cbd5e1;
        }
        .pl-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .pl-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .pl-badge-rule { background: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd; }
        .pl-badge-ml { background: #ede9fe; color: #5b21b6; border: 1px solid #ddd6fe; }
        .pl-badge-llm { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
        .pl-badge-fallback { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
        .pl-badge-critical { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }
        .pl-badge-risk { background: #ffedd5; color: #9a3412; border: 1px solid #fed7aa; }
        .pl-badge-healthy { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
        .pl-badge-neutral { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
        /* PL-MODERN-THEME */
html, body, .stApp { font-family: "Segoe UI", -apple-system, "Inter", Roboto, Helvetica, Arial, sans-serif; }
.stApp { background: radial-gradient(1100px 480px at 90% -10%, #d7f1f4 0%, rgba(215,241,244,0) 60%), #f4f7fb; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer { visibility: hidden; }
[data-testid="stMain"] h2, [data-testid="stMain"] h3 { color: #0f2942; letter-spacing: -0.01em; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b1f33 0%, #0f2942 55%, #134e5e 100%); border-right: none; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #e2e8f0; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #94a3b8; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: 0.55rem 0.8rem; border-radius: 10px; margin-bottom: 4px; transition: background 0.15s ease; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,0.08); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: rgba(34,211,238,0.16); box-shadow: inset 3px 0 0 #22d3ee; }
[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04), 0 8px 24px rgba(15,23,42,0.05); }
[data-testid="stMetricLabel"] p { color: #64748b; font-weight: 600; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
[data-testid="stMetricValue"] { color: #0f2942; font-weight: 700; }
[data-testid="stSidebar"] [data-testid="stMetric"] { background: rgba(255,255,255,0.07); border-color: rgba(255,255,255,0.14); box-shadow: none; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] p { color: #a5b4c8; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #ffffff; }
.pl-header { background: linear-gradient(120deg, #0b1f33 0%, #0f4c5c 60%, #0e7490 100%); border-radius: 18px; padding: 1.5rem 1.75rem; box-shadow: 0 12px 32px rgba(14,116,144,0.22); position: relative; overflow: hidden; }
.pl-header::after { content: ''; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px; border-radius: 50%; background: radial-gradient(circle, rgba(34,211,238,0.35), rgba(34,211,238,0)); }
.pl-card { border-radius: 14px; transition: transform 0.15s ease, box-shadow 0.15s ease; }
.pl-card:hover { transform: translateY(-2px); box-shadow: 0 10px 28px rgba(15,23,42,0.09); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #e8eef5; padding: 5px; border-radius: 12px; }
.stTabs [data-baseweb="tab"] { border-radius: 9px; padding: 8px 16px; font-weight: 600; color: #475569; height: auto; }
.stTabs [aria-selected="true"] { background: #ffffff; color: #0e7490; box-shadow: 0 1px 4px rgba(15,23,42,0.12); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 10px; font-weight: 600; transition: all 0.15s ease; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] { background: linear-gradient(135deg, #0e7490, #0891b2); color: #ffffff; border: none; box-shadow: 0 6px 16px rgba(14,116,144,0.30); }
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover { transform: translateY(-1px); box-shadow: 0 10px 22px rgba(14,116,144,0.38); }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] { border-radius: 10px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 12px; overflow: hidden; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(15,23,42,0.05); }
[data-testid="stAlert"], [data-testid="stExpander"] { border-radius: 12px; }
.pl-dashboard-hero { position: relative; overflow: hidden; padding: 2rem 2.2rem; margin-bottom: 1rem; border-radius: 22px; color: #fff; background: linear-gradient(118deg, #0b1f33 0%, #0f4c5c 58%, #0e7490 100%); box-shadow: 0 16px 38px rgba(14,116,144,0.22); }
.pl-dashboard-hero::after { content: ''; position: absolute; width: 280px; height: 280px; right: -60px; top: -150px; border-radius: 50%; background: radial-gradient(circle, rgba(103,232,249,0.34), rgba(103,232,249,0)); }
.pl-dashboard-eyebrow { position: relative; z-index: 1; margin-bottom: 0.65rem; color: #a5f3fc; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; }
.pl-dashboard-hero h1 { position: relative; z-index: 1; max-width: 720px; margin: 0; color: #fff; font-size: clamp(1.8rem, 3.2vw, 2.65rem); line-height: 1.12; letter-spacing: -0.035em; }
.pl-dashboard-hero p { position: relative; z-index: 1; max-width: 680px; margin: 0.8rem 0 0; color: #dbeafe; font-size: 1rem; line-height: 1.6; }
.pl-dashboard-section { margin: 1.4rem 0 0.2rem; color: #0f2942; font-size: 1.2rem; font-weight: 700; letter-spacing: -0.02em; }
.pl-dashboard-caption { margin: 0 0 0.8rem; color: #64748b; font-size: 0.9rem; }
@media (max-width: 720px) { .pl-dashboard-hero { padding: 1.45rem 1.25rem; border-radius: 17px; } .pl-dashboard-hero p { font-size: 0.92rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str, variant: str = "neutral") -> str:
    """Return safe HTML for a colored status or methodology badge."""
    safe_label = html.escape(label)
    safe_variant = variant if variant in {
        "rule",
        "ml",
        "llm",
        "fallback",
        "critical",
        "risk",
        "healthy",
        "neutral",
    } else "neutral"
    return f'<span class="pl-badge pl-badge-{safe_variant}">{safe_label}</span>'


def render_page_header(title: str, subtitle: str, badge_label: str | None = None, badge_variant: str = "neutral") -> None:
    """Render a consistent enterprise page banner."""
    badge = f" &nbsp;{badge_html(badge_label, badge_variant)}" if badge_label else ""
    st.markdown(
        f"""
        <div class="pl-header">
            <h1>{html.escape(title)}{badge}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_currency(amount: float | None) -> str:
    """Format dollar values cleanly for executive KPIs."""
    if amount is None:
        return "Unavailable"
    return f"${amount:,.0f}"


def risk_badge_variant(risk_level: str) -> str:
    """Map risk level text to badge CSS variant."""
    mapping = {
        "Critical": "critical",
        "At Risk": "risk",
        "Healthy": "healthy",
    }
    return mapping.get(risk_level, "neutral")
