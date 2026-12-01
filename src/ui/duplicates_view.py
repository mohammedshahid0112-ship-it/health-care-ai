"""Feature 4 UI: Smart Duplicate Lead Detection & Safe Merge Queue."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.services.deduplication import merge_duplicate_lead, scan_existing_duplicates
from src.ui.components import badge_html, format_currency, render_page_header


def render_duplicates_view(db_path: Path, default_threshold: float) -> None:
    """Render duplicate pair review cards with safe merge actions."""
    render_page_header(
        "Smart Duplicate Lead Detection",
        "Detect overlapping hospital, pharmacy, and distributor records using exact keys + TF-IDF fuzzy matching.",
        badge_label="Feature 4",
        badge_variant="risk",
    )

    if "dismissed_dup_pairs" not in st.session_state:
        st.session_state["dismissed_dup_pairs"] = set()

    threshold = st.slider(
        "Similarity Detection Threshold",
        min_value=0.50,
        max_value=0.95,
        value=float(default_threshold),
        step=0.05,
        help="Lower values flag broader fuzzy matches; higher values focus on near-exact duplicates.",
    )

    pairs = scan_existing_duplicates(db_path, threshold=threshold)
    dismissed: set[tuple[int, int]] = st.session_state["dismissed_dup_pairs"]
    visible_pairs = [
        p
        for p in pairs
        if (min(int(p["lead_a"]["id"]), int(p["lead_b"]["id"])), max(int(p["lead_a"]["id"]), int(p["lead_b"]["id"])))
        not in dismissed
    ]

    if not visible_pairs:
        st.success("No probable duplicate lead pairs detected at the current threshold.")
        if dismissed and st.button("Restore Dismissed Pairs"):
            st.session_state["dismissed_dup_pairs"] = set()
            st.rerun()
        return

    st.warning(f"Detected **{len(visible_pairs)}** probable duplicate pair(s) requiring review.")

    for idx, pair in enumerate(visible_pairs):
        a = pair["lead_a"]
        b = pair["lead_b"]
        sim = float(pair["similarity_score"])
        badge_var = "critical" if sim >= 0.88 else "risk"

        st.markdown(
            f"""
            <div class="pl-card">
                <strong>Candidate Pair #{idx + 1}</strong> &nbsp;
                {badge_html(f"{sim:.0%} Similarity — {pair['confidence_label']}", badge_var)}<br/>
                <strong>Matched Signals:</strong> <code>{', '.join(pair['matched_fields'])}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**Record A — Lead #{a['id']}**")
            st.write(f"- **Organization:** {a['company_name']}")
            st.write(f"- **Contact:** {a['contact_name']} ({a['contact_role']})")
            st.write(f"- **Email / Phone:** `{a['email']}` | `{a['phone']}`")
            st.write(f"- **Stage / ACV:** {a['stage']} | {format_currency(float(a['estimated_value']))}")
            st.write(f"- **Engagement:** {a['engagement_count']} touches | Compliance: {a['compliance_status']}")

        with col_b:
            st.markdown(f"**Record B — Lead #{b['id']}**")
            st.write(f"- **Organization:** {b['company_name']}")
            st.write(f"- **Contact:** {b['contact_name']} ({b['contact_role']})")
            st.write(f"- **Email / Phone:** `{b['email']}` | `{b['phone']}`")
            st.write(f"- **Stage / ACV:** {b['stage']} | {format_currency(float(b['estimated_value']))}")
            st.write(f"- **Engagement:** {b['engagement_count']} touches | Compliance: {b['compliance_status']}")

        btn1, btn2, btn3 = st.columns(3)
        if btn1.button(f"Keep #{a['id']} & Merge #{b['id']}", type="primary", key=f"merge_ab_{a['id']}_{b['id']}"):
            try:
                merge_duplicate_lead(db_path, int(a["id"]), int(b["id"]))
                st.toast(f"Merged Lead #{b['id']} into Lead #{a['id']}.", icon="🔗")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        if btn2.button(f"Keep #{b['id']} & Merge #{a['id']}", key=f"merge_ba_{a['id']}_{b['id']}"):
            try:
                merge_duplicate_lead(db_path, int(b["id"]), int(a["id"]))
                st.toast(f"Merged Lead #{a['id']} into Lead #{b['id']}.", icon="🔗")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        if btn3.button("Keep Both Separate", key=f"keep_{a['id']}_{b['id']}"):
            pair_key = (min(int(a["id"]), int(b["id"])), max(int(a["id"]), int(b["id"])))
            st.session_state["dismissed_dup_pairs"].add(pair_key)
            st.toast("Marked as distinct accounts for this session.", icon="👌")
            st.rerun()

        st.divider()
