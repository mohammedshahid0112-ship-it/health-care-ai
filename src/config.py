"""Application configuration and domain constants for PharmaLead AI.

Reads configuration from environment variables (and optional .env file)
so secrets and API keys are never hardcoded in source files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

ACCOUNT_TYPES: tuple[str, ...] = (
    "Hospital Network",
    "Specialty Pharmacy Chain",
    "Regional Distributor",
    "Clinical Research Org (CRO)",
    "Biotech / Infusion Center",
    "Independent Pharmacy Group",
)

THERAPEUTIC_AREAS: tuple[str, ...] = (
    "Oncology",
    "Immunology & Biologics",
    "Cardiology & Metabolic",
    "Vaccines & Cold-Chain",
    "Rare Disease",
    "Infectious Disease",
)

REGIONS: tuple[str, ...] = (
    "Northeast",
    "Southeast",
    "Midwest",
    "Southwest",
    "West Coast",
)

PIPELINE_STAGES: tuple[str, ...] = (
    "New",
    "Qualified",
    "Formulary Review",
    "Contract Negotiation",
    "Closed-Won",
    "Closed-Lost",
)

ACTIVE_STAGES: tuple[str, ...] = (
    "New",
    "Qualified",
    "Formulary Review",
    "Contract Negotiation",
)

COMPLIANCE_STATUSES: tuple[str, ...] = (
    "Verified",
    "Pending Audit",
    "Incomplete",
)

LEAD_SOURCES: tuple[str, ...] = (
    "Medical Congress",
    "Inbound Portal",
    "Distributor Referral",
    "Outbound SDR",
    "Partner Channel",
)


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    db_path: Path
    llm_provider: str
    llm_api_key: str
    llm_model: str
    duplicate_threshold: float
    stall_days_threshold: int

    @property
    def llm_enabled(self) -> bool:
        """Return True only when a supported LLM provider and API key are configured."""
        return self.llm_provider in {"openai", "gemini"} and bool(self.llm_api_key.strip())


def get_settings() -> Settings:
    """Build Settings from current environment variables."""
    raw_db = os.getenv("PHARMALEAD_DB_PATH", "data/pharmalead.db").strip() or "data/pharmalead.db"
    db_path = Path(raw_db)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    default_model = "gpt-4o-mini" if provider == "openai" else "gemini-2.5-flash"
    model = os.getenv("LLM_MODEL", "").strip() or default_model

    try:
        dup_threshold = float(os.getenv("DUPLICATE_THRESHOLD", "0.72"))
    except ValueError:
        dup_threshold = 0.72

    try:
        stall_days = int(os.getenv("STALL_DAYS_THRESHOLD", "14"))
    except ValueError:
        stall_days = 14

    return Settings(
        db_path=db_path,
        llm_provider=provider,
        llm_api_key=api_key,
        llm_model=model,
        duplicate_threshold=max(0.1, min(0.99, dup_threshold)),
        stall_days_threshold=max(1, stall_days),
    )
