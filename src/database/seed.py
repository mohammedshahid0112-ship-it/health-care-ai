"""Synthetic B2B pharmaceutical dataset generator for PharmaLead AI.

Generates realistic B2B pharma leads (hospital networks, specialty pharmacies,
regional distributors, CROs, and infusion centers) with zero patient/PHI data.
Includes historical Closed-Won / Closed-Lost records for honest Scikit-learn
training, active pipeline leads, stalled deals, and near-duplicate pairs.
"""

from __future__ import annotations

import random
from pathlib import Path

from src.config import (
    ACCOUNT_TYPES,
    LEAD_SOURCES,
    REGIONS,
    THERAPEUTIC_AREAS,
)
from src.database.db import (
    add_interaction,
    create_lead,
    create_rep,
    get_connection,
    init_db,
    log_assignment,
)
from src.models import LeadInput

REGION_CITIES: dict[str, list[tuple[str, str]]] = {
    "Northeast": [("Boston", "MA"), ("Newark", "NJ"), ("Philadelphia", "PA"), ("New Haven", "CT")],
    "Southeast": [("Atlanta", "GA"), ("Raleigh", "NC"), ("Nashville", "TN"), ("Tampa", "FL")],
    "Midwest": [("Chicago", "IL"), ("Minneapolis", "MN"), ("Indianapolis", "IN"), ("Columbus", "OH")],
    "Southwest": [("Houston", "TX"), ("Dallas", "TX"), ("Phoenix", "AZ"), ("Austin", "TX")],
    "West Coast": [("San Diego", "CA"), ("Seattle", "WA"), ("San Francisco", "CA"), ("Portland", "OR")],
}

SEED_REPS: list[dict[str, object]] = [
    {
        "name": "Elena Vance",
        "email": "elena.vance@pharmalead-demo.test",
        "region": "Northeast",
        "primary_therapeutic_area": "Oncology",
        "secondary_therapeutic_area": "Immunology & Biologics",
        "cold_chain_certified": True,
        "max_capacity": 7,
    },
    {
        "name": "Marcus Chen",
        "email": "marcus.chen@pharmalead-demo.test",
        "region": "Northeast",
        "primary_therapeutic_area": "Vaccines & Cold-Chain",
        "secondary_therapeutic_area": "Infectious Disease",
        "cold_chain_certified": True,
        "max_capacity": 7,
    },
    {
        "name": "Priya Nair",
        "email": "priya.nair@pharmalead-demo.test",
        "region": "Southeast",
        "primary_therapeutic_area": "Cardiology & Metabolic",
        "secondary_therapeutic_area": "Oncology",
        "cold_chain_certified": False,
        "max_capacity": 8,
    },
    {
        "name": "David Alvarez",
        "email": "david.alvarez@pharmalead-demo.test",
        "region": "Southeast",
        "primary_therapeutic_area": "Rare Disease",
        "secondary_therapeutic_area": "Immunology & Biologics",
        "cold_chain_certified": True,
        "max_capacity": 6,
    },
    {
        "name": "Hannah Lindqvist",
        "email": "hannah.lindqvist@pharmalead-demo.test",
        "region": "Midwest",
        "primary_therapeutic_area": "Oncology",
        "secondary_therapeutic_area": "Rare Disease",
        "cold_chain_certified": True,
        "max_capacity": 7,
    },
    {
        "name": "Omar Farooq",
        "email": "omar.farooq@pharmalead-demo.test",
        "region": "Midwest",
        "primary_therapeutic_area": "Cardiology & Metabolic",
        "secondary_therapeutic_area": "Infectious Disease",
        "cold_chain_certified": False,
        "max_capacity": 8,
    },
    {
        "name": "Sophia Patel",
        "email": "sophia.patel@pharmalead-demo.test",
        "region": "Southwest",
        "primary_therapeutic_area": "Infectious Disease",
        "secondary_therapeutic_area": "Vaccines & Cold-Chain",
        "cold_chain_certified": True,
        "max_capacity": 7,
    },
    {
        "name": "Liam O'Connor",
        "email": "liam.oconnor@pharmalead-demo.test",
        "region": "West Coast",
        "primary_therapeutic_area": "Immunology & Biologics",
        "secondary_therapeutic_area": "Oncology",
        "cold_chain_certified": True,
        "max_capacity": 7,
    },
]

ORG_PREFIXES = (
    "Beacon",
    "Meridian",
    "Summit",
    "Harborview",
    "Crestline",
    "Heartland",
    "Pacific",
    "Keystone",
    "Vanguard",
    "Solstice",
    "Northstar",
    "Cascade",
    "Pinnacle",
    "Allegiance",
    "Clearwater",
    "Riverbend",
)

ORG_SUFFIXES = (
    "Health System",
    "Specialty Rx",
    "Pharma Distribution",
    "Clinical Partners",
    "Infusion Network",
    "Medical Procurement",
    "Bioscience Supply",
)

CONTACT_FIRST = (
    "Dr. Sarah",
    "Dr. Robert",
    "Claire",
    "Anthony",
    "Nadia",
    "Kevin",
    "Meera",
    "Daniel",
    "Rachel",
    "Victor",
)

CONTACT_LAST = (
    "Whitman",
    "Kowalski",
    "Desai",
    "Mercer",
    "Tanaka",
    "Gallagher",
    "Okafor",
    "Reyes",
    "Bhatt",
    "Houghton",
)

CONTACT_ROLES = (
    "VP of Pharmacy Supply",
    "Chief Pharmacy Officer",
    "Director of Formulary Operations",
    "Head of Clinical Procurement",
    "Cold-Chain Logistics Director",
    "Specialty Distribution Lead",
)


def seed_database_if_empty(db_path: Path, random_seed: int = 42) -> bool:
    """Populate SQLite with synthetic B2B pharma data only if leads table is empty.

    Returns True if seeding ran, False if database already contained records.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        existing_leads = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        if existing_leads > 0:
            return False

    rng = random.Random(random_seed)
    rep_ids_by_region: dict[str, list[int]] = {region: [] for region in REGIONS}
    rep_names: dict[int, str] = {}

    for rep in SEED_REPS:
        rep_id = create_rep(
            db_path,
            name=str(rep["name"]),
            email=str(rep["email"]),
            region=str(rep["region"]),
            primary_therapeutic_area=str(rep["primary_therapeutic_area"]),
            secondary_therapeutic_area=str(rep["secondary_therapeutic_area"]),
            cold_chain_certified=bool(rep["cold_chain_certified"]),
            max_capacity=int(rep["max_capacity"]),
            is_available=True,
        )
        rep_ids_by_region[str(rep["region"])].append(rep_id)
        rep_names[rep_id] = str(rep["name"])

    # 1. Generate 56 historical closed leads so Scikit-learn has genuine labeled data
    for idx in range(56):
        region = REGIONS[idx % len(REGIONS)]
        city, state = rng.choice(REGION_CITIES[region])
        account_type = rng.choice(ACCOUNT_TYPES)
        therapeutic_area = rng.choice(THERAPEUTIC_AREAS)
        lead_source = rng.choice(LEAD_SOURCES)
        cold_chain = therapeutic_area in {"Vaccines & Cold-Chain", "Immunology & Biologics", "Rare Disease"} or rng.random() < 0.25

        # Build realistic winning vs losing profiles without leaking outcome directly
        strong_profile = idx % 2 == 0
        if strong_profile:
            compliance = "Verified" if rng.random() < 0.8 else "Pending Audit"
            formulary = rng.random() < 0.8
            engagement = rng.randint(5, 11)
            days_last = rng.randint(1, 10)
            est_value = round(rng.uniform(140_000, 620_000), -3)
        else:
            compliance = "Incomplete" if rng.random() < 0.65 else "Pending Audit"
            formulary = rng.random() < 0.25
            engagement = rng.randint(1, 4)
            days_last = rng.randint(15, 42)
            est_value = round(rng.uniform(45_000, 260_000), -3)

        # Outcome probability reflects real-world B2B pharma procurement signals
        win_score = 0.0
        win_score += 1.6 if compliance == "Verified" else (-1.2 if compliance == "Incomplete" else 0.1)
        win_score += 1.5 if formulary else -0.8
        win_score += 0.22 * engagement
        win_score -= 0.08 * days_last
        win_score += 0.4 if account_type in {"Hospital Network", "Specialty Pharmacy Chain"} else 0.0
        win_prob = 1.0 / (1.0 + pow(2.718281828, -win_score))
        stage = "Closed-Won" if rng.random() < win_prob else "Closed-Lost"

        prefix = ORG_PREFIXES[idx % len(ORG_PREFIXES)]
        suffix = ORG_SUFFIXES[(idx // len(ORG_PREFIXES)) % len(ORG_SUFFIXES)]
        company_name = f"{prefix} {city} {suffix}"
        first = rng.choice(CONTACT_FIRST)
        last = rng.choice(CONTACT_LAST)
        slug = f"{prefix.lower()}{idx}"
        rep_id = rng.choice(rep_ids_by_region[region])

        lead_id = create_lead(
            db_path,
            LeadInput(
                company_name=company_name,
                contact_name=f"{first} {last}",
                contact_role=rng.choice(CONTACT_ROLES),
                email=f"{last.lower()}.{idx}@{slug}.example-pharma.test",
                phone=f"555-01{idx:02d}-{(3000 + idx * 17) % 9000 + 1000}",
                account_type=account_type,
                therapeutic_area=therapeutic_area,
                region=region,
                city=city,
                state=state,
                estimated_value=est_value,
                stage=stage,
                lead_source=lead_source,
                compliance_status=compliance,
                cold_chain_required=cold_chain,
                formulary_committee_engaged=formulary,
                engagement_count=engagement,
                days_since_last_contact=days_last,
                notes=f"Historical synthetic B2B account closed as {stage}.",
                blocker_tag="" if stage == "Closed-Won" else rng.choice(["Budget Freeze", "Competitor Incumbent", "Audit Delay"]),
            ),
            assigned_rep_id=rep_id,
        )
        add_interaction(
            db_path,
            lead_id,
            "Procurement Review",
            f"Final P&T / procurement disposition recorded: {stage}.",
            sentiment="Positive" if stage == "Closed-Won" else "Negative",
            days_ago=days_last,
            update_lead_touch=False,
        )

    # 2. Generate curated active pipeline leads (healthy, stalled/at-risk, and near-duplicates)
    active_scenarios: list[dict[str, object]] = [
        {
            "company": "Northeast Oncology Associates LLC",
            "contact": "Dr. Sarah Whitman",
            "role": "Chief Pharmacy Officer",
            "email": "s.whitman@ne-oncology.example-pharma.test",
            "phone": "617-555-0142",
            "account_type": "Hospital Network",
            "therapeutic_area": "Oncology",
            "region": "Northeast",
            "city": "Boston",
            "state": "MA",
            "value": 480000.0,
            "stage": "Formulary Review",
            "source": "Medical Congress",
            "compliance": "Verified",
            "cold_chain": True,
            "formulary": True,
            "engagement": 7,
            "days_last": 3,
            "blocker": "",
            "notes": "P&T committee requested stability dossier for Q1 oncology rollout.",
            "assign_rep": rep_ids_by_region["Northeast"][0],
        },
        {
            "company": "Northeast Oncology Associates",
            "contact": "Sarah Whitman",
            "role": "VP Pharmacy",
            "email": "s.whitman@ne-oncology.example-pharma.test",
            "phone": "(617) 555-0142",
            "account_type": "Hospital Network",
            "therapeutic_area": "Oncology",
            "region": "Northeast",
            "city": "Boston",
            "state": "MA",
            "value": 465000.0,
            "stage": "New",
            "source": "Inbound Portal",
            "compliance": "Pending Audit",
            "cold_chain": True,
            "formulary": False,
            "engagement": 2,
            "days_last": 2,
            "blocker": "",
            "notes": "Duplicate inbound inquiry submitted via web portal by same hospital group.",
            "assign_rep": None,
        },
        {
            "company": "Atlantic Specialty Pharmacy Network",
            "contact": "Marcus Holloway",
            "role": "Cold-Chain Logistics Director",
            "email": "m.holloway@atlanticspecialty.example-pharma.test",
            "phone": "404-555-0188",
            "account_type": "Specialty Pharmacy Chain",
            "therapeutic_area": "Vaccines & Cold-Chain",
            "region": "Southeast",
            "city": "Atlanta",
            "state": "GA",
            "value": 540000.0,
            "stage": "Contract Negotiation",
            "source": "Distributor Referral",
            "compliance": "Pending Audit",
            "cold_chain": True,
            "formulary": True,
            "engagement": 6,
            "days_last": 24,
            "blocker": "Cold-Chain Audit Pending",
            "notes": "Stalled after legal asked for ultra-low temperature excursion SLA.",
            "assign_rep": rep_ids_by_region["Southeast"][1],
        },
        {
            "company": "Midwest Biologics & Infusion Group",
            "contact": "Dr. Priya Kulkarni",
            "role": "Director of Formulary Operations",
            "email": "pkulkarni@midwestbiologics.example-pharma.test",
            "phone": "312-555-0174",
            "account_type": "Biotech / Infusion Center",
            "therapeutic_area": "Immunology & Biologics",
            "region": "Midwest",
            "city": "Chicago",
            "state": "IL",
            "value": 390000.0,
            "stage": "Formulary Review",
            "source": "Medical Congress",
            "compliance": "Verified",
            "cold_chain": True,
            "formulary": False,
            "engagement": 4,
            "days_last": 29,
            "blocker": "Formulary Budget Freeze",
            "notes": "No response after Q4 payer reimbursement question was raised.",
            "assign_rep": rep_ids_by_region["Midwest"][0],
        },
        {
            "company": "Midwest Biologics Infusion Grp",
            "contact": "Priya Kulkarni",
            "role": "Formulary Director",
            "email": "priya.k@midwestbiologics.example-pharma.test",
            "phone": "312-555-0174",
            "account_type": "Biotech / Infusion Center",
            "therapeutic_area": "Immunology & Biologics",
            "region": "Midwest",
            "city": "Chicago",
            "state": "IL",
            "value": 395000.0,
            "stage": "Qualified",
            "source": "Outbound SDR",
            "compliance": "Verified",
            "cold_chain": True,
            "formulary": False,
            "engagement": 2,
            "days_last": 19,
            "blocker": "",
            "notes": "Captured separately at regional infusion symposium.",
            "assign_rep": rep_ids_by_region["Midwest"][0],
        },
        {
            "company": "Lone Star Regional Pharma Distributors",
            "contact": "Carlos Mendez",
            "role": "Head of Clinical Procurement",
            "email": "cmendez@lonestarpharma.example-pharma.test",
            "phone": "713-555-0129",
            "account_type": "Regional Distributor",
            "therapeutic_area": "Infectious Disease",
            "region": "Southwest",
            "city": "Houston",
            "state": "TX",
            "value": 610000.0,
            "stage": "Contract Negotiation",
            "source": "Partner Channel",
            "compliance": "Verified",
            "cold_chain": True,
            "formulary": True,
            "engagement": 9,
            "days_last": 2,
            "blocker": "",
            "notes": "Redlines mostly cleared; awaiting final volume rebate tier sign-off.",
            "assign_rep": rep_ids_by_region["Southwest"][0],
        },
        {
            "company": "Pacific Coast Rare Disease Consortium",
            "contact": "Dr. Hannah Park",
            "role": "VP of Pharmacy Supply",
            "email": "hpark@pacificrare.example-pharma.test",
            "phone": "858-555-0165",
            "account_type": "Hospital Network",
            "therapeutic_area": "Rare Disease",
            "region": "West Coast",
            "city": "San Diego",
            "state": "CA",
            "value": 720000.0,
            "stage": "Qualified",
            "source": "Inbound Portal",
            "compliance": "Incomplete",
            "cold_chain": True,
            "formulary": False,
            "engagement": 3,
            "days_last": 21,
            "blocker": "Compliance Documentation Gap",
            "notes": "High deal value but DSCSA serialization certificate not yet uploaded.",
            "assign_rep": rep_ids_by_region["West Coast"][0],
        },
        {
            "company": "Heartland Cardio Clinical Research",
            "contact": "Kevin Gallagher",
            "role": "Head of Clinical Procurement",
            "email": "kgallagher@heartlandcro.example-pharma.test",
            "phone": "612-555-0133",
            "account_type": "Clinical Research Org (CRO)",
            "therapeutic_area": "Cardiology & Metabolic",
            "region": "Midwest",
            "city": "Minneapolis",
            "state": "MN",
            "value": 245000.0,
            "stage": "New",
            "source": "Outbound SDR",
            "compliance": "Verified",
            "cold_chain": False,
            "formulary": True,
            "engagement": 5,
            "days_last": 5,
            "blocker": "",
            "notes": "Phase III trial supply inquiry; needs territory rep assignment.",
            "assign_rep": None,
        },
        {
            "company": "Piedmont Independent Pharmacy Alliance",
            "contact": "Nadia Okafor",
            "role": "Specialty Distribution Lead",
            "email": "nokafor@piedmontrx.example-pharma.test",
            "phone": "919-555-0151",
            "account_type": "Independent Pharmacy Group",
            "therapeutic_area": "Cardiology & Metabolic",
            "region": "Southeast",
            "city": "Raleigh",
            "state": "NC",
            "value": 175000.0,
            "stage": "Qualified",
            "source": "Inbound Portal",
            "compliance": "Verified",
            "cold_chain": False,
            "formulary": False,
            "engagement": 4,
            "days_last": 16,
            "blocker": "Competitor Incumbent",
            "notes": "Evaluating switching generic + branded cardio bundle from current wholesaler.",
            "assign_rep": rep_ids_by_region["Southeast"][0],
        },
        {
            "company": "Cascade Biologics Specialty Hub",
            "contact": "Daniel Tanaka",
            "role": "Chief Pharmacy Officer",
            "email": "dtanaka@cascadebio.example-pharma.test",
            "phone": "206-555-0190",
            "account_type": "Specialty Pharmacy Chain",
            "therapeutic_area": "Immunology & Biologics",
            "region": "West Coast",
            "city": "Seattle",
            "state": "WA",
            "value": 510000.0,
            "stage": "Formulary Review",
            "source": "Partner Channel",
            "compliance": "Verified",
            "cold_chain": True,
            "formulary": True,
            "engagement": 8,
            "days_last": 4,
            "blocker": "",
            "notes": "Positive clinical efficacy review completed last week.",
            "assign_rep": rep_ids_by_region["West Coast"][0],
        },
        {
            "company": "Keystone Vaccine Logistics Partners",
            "contact": "Rachel Mercer",
            "role": "Cold-Chain Logistics Director",
            "email": "rmercer@keystonevaccine.example-pharma.test",
            "phone": "215-555-0118",
            "account_type": "Regional Distributor",
            "therapeutic_area": "Vaccines & Cold-Chain",
            "region": "Northeast",
            "city": "Philadelphia",
            "state": "PA",
            "value": 430000.0,
            "stage": "New",
            "source": "Distributor Referral",
            "compliance": "Pending Audit",
            "cold_chain": True,
            "formulary": False,
            "engagement": 3,
            "days_last": 7,
            "blocker": "",
            "notes": "Needs cold-chain certified Northeast rep for initial qualification.",
            "assign_rep": None,
        },
        {
            "company": "Sonoran Desert Infusion Centers",
            "contact": "Victor Reyes",
            "role": "VP of Pharmacy Supply",
            "email": "vreyes@sonoraninfusion.example-pharma.test",
            "phone": "602-555-0147",
            "account_type": "Biotech / Infusion Center",
            "therapeutic_area": "Oncology",
            "region": "Southwest",
            "city": "Phoenix",
            "state": "AZ",
            "value": 310000.0,
            "stage": "Qualified",
            "source": "Medical Congress",
            "compliance": "Pending Audit",
            "cold_chain": True,
            "formulary": False,
            "engagement": 2,
            "days_last": 26,
            "blocker": "Champion Turnover",
            "notes": "Original procurement lead changed roles; awaiting introduction to interim director.",
            "assign_rep": rep_ids_by_region["Southwest"][0],
        },
    ]

    for sc in active_scenarios:
        rep_id = sc["assign_rep"]
        lead_id = create_lead(
            db_path,
            LeadInput(
                company_name=str(sc["company"]),
                contact_name=str(sc["contact"]),
                contact_role=str(sc["role"]),
                email=str(sc["email"]),
                phone=str(sc["phone"]),
                account_type=str(sc["account_type"]),
                therapeutic_area=str(sc["therapeutic_area"]),
                region=str(sc["region"]),
                city=str(sc["city"]),
                state=str(sc["state"]),
                estimated_value=float(sc["value"]),
                stage=str(sc["stage"]),
                lead_source=str(sc["source"]),
                compliance_status=str(sc["compliance"]),
                cold_chain_required=bool(sc["cold_chain"]),
                formulary_committee_engaged=bool(sc["formulary"]),
                engagement_count=int(sc["engagement"]),
                days_since_last_contact=int(sc["days_last"]),
                notes=str(sc["notes"]),
                blocker_tag=str(sc["blocker"]),
            ),
            assigned_rep_id=int(rep_id) if rep_id is not None else None,
        )
        add_interaction(
            db_path,
            lead_id,
            "Account Discovery",
            str(sc["notes"]),
            sentiment="Negative" if int(sc["days_last"]) >= 18 else "Positive",
            days_ago=int(sc["days_last"]),
            update_lead_touch=False,
        )
        if rep_id is not None:
            log_assignment(
                db_path,
                lead_id=lead_id,
                rep_id=int(rep_id),
                rep_name=rep_names[int(rep_id)],
                territory=str(sc["region"]),
                rationale=f"Region match: {sc["region"]} lead routed to its territory owner (synthetic demo roster).",
                fit_score=85.0,
            )

    return True
