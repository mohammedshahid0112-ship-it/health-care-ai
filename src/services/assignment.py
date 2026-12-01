"""Feature 2: Intelligent Territory & Workload Assignment.

Matches B2B pharmaceutical leads to sales representatives by territory region,
therapeutic specialty, cold-chain certification, and live active-lead capacity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.config import ACTIVE_STAGES
from src.database.db import (
    get_lead,
    list_leads,
    list_reps_with_load,
    log_assignment,
    update_lead_fields,
)
from src.models import AssignmentResult


def evaluate_rep_fit(lead: Mapping[str, Any], rep: Mapping[str, Any]) -> tuple[float, str]:
    """Score how well a sales representative fits a lead and explain why."""
    score = 0.0
    reasons: list[str] = []

    lead_region = str(lead.get("region", ""))
    rep_region = str(rep.get("region", ""))
    if lead_region == rep_region:
        score += 40.0
        reasons.append(f"Region match ({rep_region})")
    else:
        score += 8.0
        reasons.append(f"Cross-region backup ({rep_region} -> {lead_region})")

    lead_ta = str(lead.get("therapeutic_area", ""))
    if lead_ta == rep.get("primary_therapeutic_area"):
        score += 25.0
        reasons.append(f"Primary specialty match ({lead_ta})")
    elif lead_ta == rep.get("secondary_therapeutic_area"):
        score += 15.0
        reasons.append(f"Secondary specialty match ({lead_ta})")
    else:
        score += 4.0
        reasons.append("General therapeutic coverage")

    cold_needed = bool(lead.get("cold_chain_required", False))
    rep_certified = bool(rep.get("cold_chain_certified", False))
    if cold_needed and rep_certified:
        score += 15.0
        reasons.append("Cold-chain certified")
    elif cold_needed and not rep_certified:
        score -= 25.0
        reasons.append("Missing cold-chain certification (-25 penalty)")
    else:
        score += 10.0

    active_load = int(rep.get("active_lead_count", 0) or 0)
    max_cap = max(1, int(rep.get("max_capacity", 8) or 8))
    if active_load >= max_cap:
        score -= 30.0
        reasons.append(f"At/over capacity ({active_load}/{max_cap} active)")
    else:
        remaining_ratio = (max_cap - active_load) / max_cap
        cap_pts = round(20.0 * remaining_ratio, 1)
        score += cap_pts
        reasons.append(f"Open capacity ({active_load}/{max_cap} active)")

    return round(max(0.0, min(100.0, score)), 1), "; ".join(reasons)


def recommend_reps_for_lead(db_path: Path, lead: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rank all available sales representatives for a given lead."""
    reps = [r for r in list_reps_with_load(db_path) if bool(r.get("is_available", 1))]
    if not reps:
        return []

    ranked: list[dict[str, Any]] = []
    for rep in reps:
        fit_score, rationale = evaluate_rep_fit(lead, rep)
        ranked.append(
            {
                "rep": rep,
                "fit_score": fit_score,
                "rationale": rationale,
            }
        )

    ranked.sort(
        key=lambda item: (
            item["fit_score"],
            int(item["rep"]["max_capacity"]) - int(item["rep"]["active_lead_count"]),
        ),
        reverse=True,
    )
    return ranked


def assign_lead_intelligently(
    db_path: Path,
    lead_id: int,
    override_rep_id: int | None = None,
) -> AssignmentResult:
    """Assign a lead to the best-fit available rep (or a validated manual override)."""
    lead = get_lead(db_path, lead_id)
    if lead is None:
        raise ValueError(f"Lead #{lead_id} not found.")
    if lead.get("is_duplicate_of") is not None:
        raise ValueError(f"Lead #{lead_id} is an archived duplicate and cannot be assigned.")

    reps = list_reps_with_load(db_path)
    if override_rep_id is not None:
        chosen_rep = next((r for r in reps if int(r["id"]) == override_rep_id), None)
        if chosen_rep is None:
            raise ValueError(f"Representative #{override_rep_id} not found.")
        fit_score, base_rationale = evaluate_rep_fit(lead, chosen_rep)
        rationale = f"Manual assignment override: {base_rationale}"
    else:
        ranked = recommend_reps_for_lead(db_path, lead)
        if not ranked:
            raise ValueError("No available sales representatives found for assignment.")
        chosen_rep = ranked[0]["rep"]
        fit_score = float(ranked[0]["fit_score"])
        rationale = str(ranked[0]["rationale"])

    rep_id = int(chosen_rep["id"])
    rep_name = str(chosen_rep["name"])
    load_before = int(chosen_rep["active_lead_count"])
    already_assigned_here = lead.get("assigned_rep_id") == rep_id
    is_active = lead.get("stage") in ACTIVE_STAGES
    load_after = load_before if (already_assigned_here or not is_active) else load_before + 1

    update_lead_fields(db_path, lead_id, {"assigned_rep_id": rep_id})
    log_assignment(
        db_path,
        lead_id=lead_id,
        rep_id=rep_id,
        rep_name=rep_name,
        territory=str(chosen_rep["region"]),
        rationale=rationale,
        fit_score=fit_score,
    )

    return AssignmentResult(
        lead_id=lead_id,
        assigned_rep_id=rep_id,
        assigned_rep_name=rep_name,
        territory=str(chosen_rep["region"]),
        rationale=rationale,
        fit_score=fit_score,
        rep_load_before=load_before,
        rep_load_after=load_after,
        rep_capacity=int(chosen_rep["max_capacity"]),
    )


def auto_assign_unassigned_leads(db_path: Path) -> list[AssignmentResult]:
    """Assign all active, non-duplicate unassigned leads sequentially to preserve load balance."""
    unassigned = [
        lead
        for lead in list_leads(db_path, include_merged=False)
        if lead.get("assigned_rep_id") is None and lead.get("stage") in ACTIVE_STAGES
    ]
    results: list[AssignmentResult] = []
    for lead in sorted(unassigned, key=lambda item: float(item["estimated_value"]), reverse=True):
        results.append(assign_lead_intelligently(db_path, int(lead["id"])))
    return results
