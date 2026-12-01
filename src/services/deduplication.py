"""Feature 4: Smart Duplicate Lead Detection & Safe Merge.

Combines normalized exact matching (email, domain, phone), difflib sequence
similarity, and Scikit-learn TF-IDF character n-gram cosine similarity to flag
duplicate B2B pharmaceutical accounts before intake and across existing leads.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.database.db import (
    add_interaction,
    get_connection,
    get_lead,
    list_leads,
    update_lead_fields,
)
from src.models import (
    DuplicateMatch,
    normalize_company_name,
    normalize_email,
    normalize_phone,
)

FREE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com"}
)


def _email_domain(email: str) -> str:
    clean = normalize_email(email)
    return clean.split("@", 1)[1] if "@" in clean else ""


def _confidence_label(score: float) -> str:
    if score >= 0.88:
        return "High Confidence Duplicate"
    if score >= 0.72:
        return "Probable Duplicate"
    return "Possible Match"


def score_duplicate_pair(
    candidate: Mapping[str, Any],
    existing: Mapping[str, Any],
    tfidf_company_sim: float = 0.0,
) -> tuple[float, list[str]]:
    """Compute similarity [0.0-1.0] and matched fields between two lead records."""
    matched_fields: list[str] = []
    score = 0.0

    cand_email = normalize_email(str(candidate.get("email", "")))
    ex_email = normalize_email(str(existing.get("email", "")))
    if cand_email and cand_email == ex_email:
        score += 0.55
        matched_fields.append("Exact Email")
    else:
        cand_dom = _email_domain(cand_email)
        ex_dom = _email_domain(ex_email)
        if cand_dom and cand_dom == ex_dom and cand_dom not in FREE_EMAIL_DOMAINS:
            score += 0.22
            matched_fields.append("Corporate Email Domain")

    cand_phone = normalize_phone(str(candidate.get("phone", "")))
    ex_phone = normalize_phone(str(existing.get("normalized_phone") or existing.get("phone", "")))
    if len(cand_phone) >= 7 and cand_phone == ex_phone:
        score += 0.35
        matched_fields.append("Phone Number")

    cand_comp = normalize_company_name(str(candidate.get("company_name", "")))
    ex_comp = normalize_company_name(
        str(existing.get("normalized_company") or existing.get("company_name", ""))
    )
    if cand_comp and ex_comp:
        seq_ratio = SequenceMatcher(None, cand_comp, ex_comp).ratio()
        comp_sim = max(seq_ratio, float(tfidf_company_sim))
        if comp_sim >= 0.72:
            score += 0.45 * comp_sim
            matched_fields.append(f"Organization Name ({comp_sim:.0%})")

    cand_contact = str(candidate.get("contact_name", "")).strip().lower()
    ex_contact = str(existing.get("contact_name", "")).strip().lower()
    if cand_contact and ex_contact:
        contact_sim = SequenceMatcher(None, cand_contact, ex_contact).ratio()
        if contact_sim >= 0.82:
            score += 0.15
            matched_fields.append("Contact Name")

    cand_city = str(candidate.get("city", "")).strip().lower()
    ex_city = str(existing.get("city", "")).strip().lower()
    cand_state = str(candidate.get("state", "")).strip().upper()
    ex_state = str(existing.get("state", "")).strip().upper()
    if cand_city and cand_city == ex_city and cand_state and cand_state == ex_state:
        score += 0.08
        matched_fields.append("City & State")

    return min(1.0, round(score, 4)), matched_fields


def _compute_company_tfidf_matrix(names: list[str]):
    """Build character n-gram TF-IDF cosine similarity matrix for organization names."""
    if not names or all(not n for n in names):
        return None
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform([n or " " for n in names])
    return cosine_similarity(matrix)


def find_duplicates_for_candidate(
    db_path: Path,
    candidate: Mapping[str, Any],
    *,
    threshold: float = 0.72,
    exclude_lead_id: int | None = None,
) -> list[DuplicateMatch]:
    """Check a new or edited lead against all active records in SQLite."""
    existing_leads = [
        lead
        for lead in list_leads(db_path, include_merged=False)
        if exclude_lead_id is None or int(lead["id"]) != exclude_lead_id
    ]
    if not existing_leads:
        return []

    cand_norm = normalize_company_name(str(candidate.get("company_name", "")))
    all_names = [cand_norm] + [
        normalize_company_name(str(lead.get("normalized_company") or lead.get("company_name", "")))
        for lead in existing_leads
    ]
    sim_matrix = _compute_company_tfidf_matrix(all_names)

    matches: list[DuplicateMatch] = []
    for idx, existing in enumerate(existing_leads):
        tfidf_sim = float(sim_matrix[0, idx + 1]) if sim_matrix is not None else 0.0
        sim_score, matched_fields = score_duplicate_pair(candidate, existing, tfidf_company_sim=tfidf_sim)
        if sim_score >= threshold and matched_fields:
            matches.append(
                DuplicateMatch(
                    existing_lead_id=int(existing["id"]),
                    existing_company_name=str(existing["company_name"]),
                    existing_contact_name=str(existing["contact_name"]),
                    existing_email=str(existing["email"]),
                    existing_stage=str(existing["stage"]),
                    similarity_score=sim_score,
                    confidence_label=_confidence_label(sim_score),
                    matched_fields=matched_fields,
                )
            )

    matches.sort(key=lambda m: m.similarity_score, reverse=True)
    return matches


def scan_existing_duplicates(db_path: Path, threshold: float = 0.72) -> list[dict[str, Any]]:
    """Scan all active leads in SQLite and return ranked probable duplicate pairs."""
    leads = list_leads(db_path, include_merged=False)
    if len(leads) < 2:
        return []

    names = [
        normalize_company_name(str(lead.get("normalized_company") or lead.get("company_name", "")))
        for lead in leads
    ]
    sim_matrix = _compute_company_tfidf_matrix(names)

    pairs: list[dict[str, Any]] = []
    for i in range(len(leads)):
        for j in range(i + 1, len(leads)):
            # Skip pairs where both are already closed historical deals
            if leads[i]["stage"] in {"Closed-Won", "Closed-Lost"} and leads[j]["stage"] in {
                "Closed-Won",
                "Closed-Lost",
            }:
                continue
            tfidf_sim = float(sim_matrix[i, j]) if sim_matrix is not None else 0.0
            sim_score, matched_fields = score_duplicate_pair(leads[i], leads[j], tfidf_company_sim=tfidf_sim)
            if sim_score >= threshold and matched_fields:
                pairs.append(
                    {
                        "lead_a": leads[i],
                        "lead_b": leads[j],
                        "similarity_score": sim_score,
                        "confidence_label": _confidence_label(sim_score),
                        "matched_fields": matched_fields,
                    }
                )

    pairs.sort(key=lambda item: item["similarity_score"], reverse=True)
    return pairs


def merge_duplicate_lead(db_path: Path, primary_lead_id: int, duplicate_lead_id: int) -> None:
    """Safely merge a duplicate lead into a primary record and archive the duplicate."""
    if primary_lead_id == duplicate_lead_id:
        raise ValueError("Primary lead and duplicate lead cannot be the same record.")

    primary = get_lead(db_path, primary_lead_id)
    duplicate = get_lead(db_path, duplicate_lead_id)
    if primary is None or duplicate is None:
        raise ValueError("One or both lead IDs do not exist.")
    if duplicate.get("is_duplicate_of") is not None:
        raise ValueError(f"Lead #{duplicate_lead_id} has already been merged.")
    if primary.get("is_duplicate_of") is not None:
        raise ValueError(f"Primary lead #{primary_lead_id} is itself an archived duplicate.")

    compliance_rank = {"Verified": 3, "Pending Audit": 2, "Incomplete": 1}
    best_compliance = (
        primary["compliance_status"]
        if compliance_rank.get(primary["compliance_status"], 0)
        >= compliance_rank.get(duplicate["compliance_status"], 0)
        else duplicate["compliance_status"]
    )

    merged_notes = primary["notes"].strip()
    dup_note = duplicate["notes"].strip()
    if dup_note and dup_note not in merged_notes:
        merged_notes = f"{merged_notes}\n[Merged from Lead #{duplicate_lead_id}]: {dup_note}".strip()

    update_lead_fields(
        db_path,
        primary_lead_id,
        {
            "estimated_value": max(float(primary["estimated_value"]), float(duplicate["estimated_value"])),
            "engagement_count": int(primary["engagement_count"]) + int(duplicate["engagement_count"]),
            "days_since_last_contact": min(
                int(primary["days_since_last_contact"]),
                int(duplicate["days_since_last_contact"]),
            ),
            "compliance_status": best_compliance,
            "cold_chain_required": bool(primary["cold_chain_required"]) or bool(duplicate["cold_chain_required"]),
            "formulary_committee_engaged": bool(primary["formulary_committee_engaged"])
            or bool(duplicate["formulary_committee_engaged"]),
            "notes": merged_notes,
        },
    )

    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE interactions SET lead_id = ? WHERE lead_id = ?",
            (primary_lead_id, duplicate_lead_id),
        )
        conn.commit()

    update_lead_fields(db_path, duplicate_lead_id, {"is_duplicate_of": primary_lead_id})
    add_interaction(
        db_path,
        primary_lead_id,
        "Duplicate Merge",
        f"Merged duplicate record #{duplicate_lead_id} ({duplicate['company_name']}) into this account.",
        sentiment="Neutral",
        days_ago=0,
        update_lead_touch=False,
    )
