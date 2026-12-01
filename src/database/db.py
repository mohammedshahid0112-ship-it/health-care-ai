"""SQLite database schema, connection management, and CRUD helpers."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ACTIVE_STAGES
from src.models import (
    LeadInput,
    normalize_company_name,
    normalize_email,
    normalize_phone,
    validate_lead_input,
)

ALLOWED_LEAD_UPDATE_FIELDS: frozenset[str] = frozenset(
    {
        "company_name",
        "contact_name",
        "contact_role",
        "email",
        "phone",
        "account_type",
        "therapeutic_area",
        "region",
        "city",
        "state",
        "estimated_value",
        "stage",
        "lead_source",
        "compliance_status",
        "cold_chain_required",
        "formulary_committee_engaged",
        "engagement_count",
        "days_since_last_contact",
        "notes",
        "blocker_tag",
        "assigned_rep_id",
        "is_duplicate_of",
    }
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path) -> None:
    """Create all PharmaLead AI SQLite tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                region TEXT NOT NULL,
                primary_therapeutic_area TEXT NOT NULL,
                secondary_therapeutic_area TEXT NOT NULL,
                cold_chain_certified INTEGER NOT NULL DEFAULT 0,
                max_capacity INTEGER NOT NULL DEFAULT 8,
                is_available INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_name TEXT NOT NULL,
                normalized_company TEXT NOT NULL,
                contact_name TEXT NOT NULL,
                contact_role TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT NOT NULL,
                normalized_phone TEXT NOT NULL,
                account_type TEXT NOT NULL,
                therapeutic_area TEXT NOT NULL,
                region TEXT NOT NULL,
                city TEXT NOT NULL,
                state TEXT NOT NULL,
                estimated_value REAL NOT NULL,
                stage TEXT NOT NULL,
                lead_source TEXT NOT NULL,
                compliance_status TEXT NOT NULL,
                cold_chain_required INTEGER NOT NULL DEFAULT 0,
                formulary_committee_engaged INTEGER NOT NULL DEFAULT 0,
                engagement_count INTEGER NOT NULL DEFAULT 1,
                days_since_last_contact INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                blocker_tag TEXT NOT NULL DEFAULT '',
                assigned_rep_id INTEGER REFERENCES reps(id) ON DELETE SET NULL,
                is_duplicate_of INTEGER REFERENCES leads(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                interaction_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                sentiment TEXT NOT NULL DEFAULT 'Neutral',
                days_ago INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assignment_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                rep_id INTEGER REFERENCES reps(id) ON DELETE SET NULL,
                rep_name TEXT NOT NULL,
                territory TEXT NOT NULL,
                rationale TEXT NOT NULL,
                fit_score REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rescue_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                generation_mode TEXT NOT NULL,
                root_cause_summary TEXT NOT NULL,
                next_best_actions_json TEXT NOT NULL,
                outreach_subject TEXT NOT NULL,
                outreach_draft TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def create_lead(db_path: Path, payload: LeadInput, assigned_rep_id: int | None = None) -> int:
    """Validate and insert a new B2B pharmaceutical lead into SQLite."""
    errors = validate_lead_input(payload)
    if errors:
        raise ValueError("; ".join(errors))

    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO leads (
                company_name, normalized_company, contact_name, contact_role,
                email, phone, normalized_phone, account_type, therapeutic_area,
                region, city, state, estimated_value, stage, lead_source,
                compliance_status, cold_chain_required, formulary_committee_engaged,
                engagement_count, days_since_last_contact, notes, blocker_tag,
                assigned_rep_id, is_duplicate_of, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                payload.company_name.strip(),
                normalize_company_name(payload.company_name),
                payload.contact_name.strip(),
                payload.contact_role.strip(),
                normalize_email(payload.email),
                payload.phone.strip(),
                normalize_phone(payload.phone),
                payload.account_type,
                payload.therapeutic_area,
                payload.region,
                payload.city.strip(),
                payload.state.strip().upper(),
                float(payload.estimated_value),
                payload.stage,
                payload.lead_source,
                payload.compliance_status,
                1 if payload.cold_chain_required else 0,
                1 if payload.formulary_committee_engaged else 0,
                int(payload.engagement_count),
                int(payload.days_since_last_contact),
                payload.notes.strip(),
                payload.blocker_tag.strip(),
                assigned_rep_id,
                now,
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_lead(db_path: Path, lead_id: int) -> dict[str, Any] | None:
    """Fetch a single lead joined with its assigned rep name."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT l.*, r.name AS assigned_rep_name, r.region AS assigned_rep_region
            FROM leads l
            LEFT JOIN reps r ON l.assigned_rep_id = r.id
            WHERE l.id = ?
            """,
            (lead_id,),
        ).fetchone()
    return dict(row) if row else None


def list_leads(db_path: Path, include_merged: bool = False) -> list[dict[str, Any]]:
    """Return leads ordered by newest update first."""
    where_clause = "" if include_merged else "WHERE l.is_duplicate_of IS NULL"
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT l.*, r.name AS assigned_rep_name, r.region AS assigned_rep_region
            FROM leads l
            LEFT JOIN reps r ON l.assigned_rep_id = r.id
            {where_clause}
            ORDER BY l.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def update_lead_fields(db_path: Path, lead_id: int, updates: dict[str, Any]) -> None:
    """Safely update allow-listed lead columns and recompute normalized keys when needed."""
    if not updates:
        return

    invalid = set(updates.keys()) - ALLOWED_LEAD_UPDATE_FIELDS
    if invalid:
        raise ValueError(f"Unsupported lead fields for update: {', '.join(sorted(invalid))}")

    prepared: dict[str, Any] = dict(updates)
    if "company_name" in prepared:
        prepared["normalized_company"] = normalize_company_name(str(prepared["company_name"]))
    if "email" in prepared:
        prepared["email"] = normalize_email(str(prepared["email"]))
    if "phone" in prepared:
        prepared["normalized_phone"] = normalize_phone(str(prepared["phone"]))
    if "cold_chain_required" in prepared:
        prepared["cold_chain_required"] = 1 if prepared["cold_chain_required"] else 0
    if "formulary_committee_engaged" in prepared:
        prepared["formulary_committee_engaged"] = 1 if prepared["formulary_committee_engaged"] else 0

    prepared["updated_at"] = utc_now_iso()

    assignments = ", ".join(f"{col} = ?" for col in prepared.keys())
    values = list(prepared.values()) + [lead_id]

    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE leads SET {assignments} WHERE id = ?", values)
        if cur.rowcount == 0:
            raise ValueError(f"Lead #{lead_id} not found.")
        conn.commit()


def create_rep(
    db_path: Path,
    *,
    name: str,
    email: str,
    region: str,
    primary_therapeutic_area: str,
    secondary_therapeutic_area: str,
    cold_chain_certified: bool,
    max_capacity: int = 8,
    is_available: bool = True,
) -> int:
    """Insert a sales representative into the territory roster."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO reps (
                name, email, region, primary_therapeutic_area,
                secondary_therapeutic_area, cold_chain_certified,
                max_capacity, is_available
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name.strip(),
                normalize_email(email),
                region,
                primary_therapeutic_area,
                secondary_therapeutic_area,
                1 if cold_chain_certified else 0,
                max(1, int(max_capacity)),
                1 if is_available else 0,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_reps_with_load(db_path: Path) -> list[dict[str, Any]]:
    """Return all reps with live active lead counts computed from SQLite."""
    placeholders = ", ".join("?" for _ in ACTIVE_STAGES)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                r.*,
                COUNT(l.id) AS active_lead_count,
                COALESCE(SUM(l.estimated_value), 0.0) AS active_pipeline_value
            FROM reps r
            LEFT JOIN leads l
                ON l.assigned_rep_id = r.id
                AND l.is_duplicate_of IS NULL
                AND l.stage IN ({placeholders})
            GROUP BY r.id
            ORDER BY r.region, r.name
            """,
            tuple(ACTIVE_STAGES),
        ).fetchall()
    return [dict(row) for row in rows]


def update_rep_availability(db_path: Path, rep_id: int, is_available: bool, max_capacity: int | None = None) -> None:
    """Update a rep's availability or capacity limit."""
    with get_connection(db_path) as conn:
        if max_capacity is not None:
            conn.execute(
                "UPDATE reps SET is_available = ?, max_capacity = ? WHERE id = ?",
                (1 if is_available else 0, max(1, int(max_capacity)), rep_id),
            )
        else:
            conn.execute(
                "UPDATE reps SET is_available = ? WHERE id = ?",
                (1 if is_available else 0, rep_id),
            )
        conn.commit()


def add_interaction(
    db_path: Path,
    lead_id: int,
    interaction_type: str,
    summary: str,
    sentiment: str = "Neutral",
    days_ago: int = 0,
    update_lead_touch: bool = True,
) -> int:
    """Record an interaction and optionally update the lead's engagement telemetry."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO interactions (lead_id, interaction_type, summary, sentiment, days_ago, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (lead_id, interaction_type, summary.strip(), sentiment, max(0, int(days_ago)), now),
        )
        if update_lead_touch:
            conn.execute(
                """
                UPDATE leads
                SET engagement_count = engagement_count + 1,
                    days_since_last_contact = MIN(days_since_last_contact, ?),
                    updated_at = ?
                WHERE id = ?
                """,
                (max(0, int(days_ago)), now, lead_id),
            )
        conn.commit()
        return int(cur.lastrowid)


def list_interactions(db_path: Path, lead_id: int) -> list[dict[str, Any]]:
    """Return interactions for a lead ordered from most recent to oldest."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM interactions WHERE lead_id = ? ORDER BY days_ago ASC, id DESC",
            (lead_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def log_assignment(
    db_path: Path,
    *,
    lead_id: int,
    rep_id: int,
    rep_name: str,
    territory: str,
    rationale: str,
    fit_score: float,
) -> int:
    """Persist an auditable territory assignment event."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO assignment_logs (lead_id, rep_id, rep_name, territory, rationale, fit_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (lead_id, rep_id, rep_name, territory, rationale, float(fit_score), utc_now_iso()),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_assignment_logs(db_path: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent assignment audit records joined with lead company names."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT a.*, l.company_name
            FROM assignment_logs a
            JOIN leads l ON l.id = a.lead_id
            ORDER BY a.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def log_rescue_plan(
    db_path: Path,
    *,
    lead_id: int,
    risk_score: int,
    risk_level: str,
    generation_mode: str,
    root_cause_summary: str,
    next_best_actions: list[str],
    outreach_subject: str,
    outreach_draft: str,
) -> int:
    """Store a generated Rescue Copilot playbook for auditability."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO rescue_logs (
                lead_id, risk_score, risk_level, generation_mode,
                root_cause_summary, next_best_actions_json,
                outreach_subject, outreach_draft, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lead_id,
                int(risk_score),
                risk_level,
                generation_mode,
                root_cause_summary,
                json.dumps(next_best_actions),
                outreach_subject,
                outreach_draft,
                utc_now_iso(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_rescue_logs(db_path: Path, lead_id: int | None = None, limit: int = 25) -> list[dict[str, Any]]:
    """Fetch rescue copilot history, optionally filtered by lead_id."""
    with get_connection(db_path) as conn:
        if lead_id is not None:
            rows = conn.execute(
                "SELECT * FROM rescue_logs WHERE lead_id = ? ORDER BY id DESC LIMIT ?",
                (lead_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.*, l.company_name
                FROM rescue_logs r
                JOIN leads l ON l.id = r.lead_id
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(row) for row in rows]
