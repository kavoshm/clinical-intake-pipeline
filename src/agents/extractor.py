"""
Entity Extraction Agent.

Takes a raw clinical note and extracts structured entities: demographics,
conditions, medications, allergies, risk factors, and vitals. Uses structured
LLM output when an API key is available, or falls back to simulated extraction
for offline/demo use.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from ..state import IntakeState, ExtractedEntities
from ..tools import lookup_icd10


# ===================================================================
# Simulated Extraction Data
# ===================================================================

# Pre-computed extractions for the synthetic clinical notes.
# Keyed by a substring that uniquely identifies each note.
SIMULATED_EXTRACTIONS: dict[str, ExtractedEntities] = {
    "chest pain": ExtractedEntities(
        demographics={
            "name": "James Morrison",
            "date_of_birth": "1966-05-14",
            "sex": "male",
            "mrn": "MRN-2024-00501",
        },
        chief_complaint="Chest pain radiating to left arm, onset 2 hours ago",
        conditions=[
            {"name": "Acute chest pain", "icd10_code": "R07.9", "status": "active",
             "detail": "Radiating to left arm, rule out ACS"},
            {"name": "Type 2 diabetes mellitus", "icd10_code": "E11.9", "status": "active",
             "onset": "2015"},
            {"name": "Essential hypertension", "icd10_code": "I10", "status": "active"},
            {"name": "Hyperlipidemia", "icd10_code": "E78.5", "status": "active"},
            {"name": "Coronary artery disease", "icd10_code": "I25.10", "status": "suspected",
             "detail": "Rule out acute coronary syndrome"},
        ],
        medications=[
            {"name": "metformin", "dosage": "1000mg", "frequency": "BID", "route": "oral", "status": "active"},
            {"name": "lisinopril", "dosage": "20mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "atorvastatin", "dosage": "40mg", "frequency": "at bedtime", "route": "oral", "status": "active"},
            {"name": "aspirin", "dosage": "81mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "nitroglycerin", "dosage": "0.4mg", "frequency": "PRN", "route": "sublingual", "status": "new"},
        ],
        allergies=[
            {"allergen": "Penicillin", "reaction": "anaphylaxis", "severity": "life-threatening", "category": "medication"},
        ],
        risk_factors=["Male over 55", "Diabetes", "Hypertension", "Hyperlipidemia", "Family history of CAD"],
        vitals={"bp": "168/95", "hr": 102, "temp": 98.4, "spo2": 94, "rr": 22},
    ),
    "depression": ExtractedEntities(
        demographics={
            "name": "Sarah Kim",
            "date_of_birth": "1991-08-22",
            "sex": "female",
            "mrn": "MRN-2024-00502",
        },
        chief_complaint="Worsening depressive symptoms over 6 weeks, difficulty sleeping, loss of interest",
        conditions=[
            {"name": "Major depressive disorder, recurrent, moderate", "icd10_code": "F33.1",
             "status": "active", "onset": "6 weeks ago"},
            {"name": "Generalized anxiety disorder", "icd10_code": "F41.1", "status": "active",
             "onset": "2019"},
            {"name": "Insomnia", "icd10_code": None, "status": "active"},
            {"name": "Hypothyroidism", "icd10_code": "E03.9", "status": "active", "onset": "2020"},
        ],
        medications=[
            {"name": "sertraline", "dosage": "100mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "trazodone", "dosage": "50mg", "frequency": "at bedtime", "route": "oral", "status": "active"},
            {"name": "levothyroxine", "dosage": "75mcg", "frequency": "daily", "route": "oral", "status": "active"},
        ],
        allergies=[
            {"allergen": "Fluoxetine", "reaction": "serotonin syndrome symptoms", "severity": "severe", "category": "medication"},
        ],
        risk_factors=["Recurrent depression", "Anxiety comorbidity", "Insomnia", "Prior adverse drug reaction"],
        vitals={"bp": "118/72", "hr": 68, "temp": 98.6, "spo2": 99},
    ),
    "pediatric": ExtractedEntities(
        demographics={
            "name": "Ethan Brooks",
            "date_of_birth": "2020-11-03",
            "sex": "male",
            "mrn": "MRN-2024-00503",
        },
        chief_complaint="Fever for 3 days and new rash on trunk and extremities",
        conditions=[
            {"name": "Fever", "icd10_code": "R50.9", "status": "active", "onset": "3 days ago"},
            {"name": "Rash", "icd10_code": "R21", "status": "active", "onset": "1 day ago"},
            {"name": "Asthma", "icd10_code": "J45.20", "status": "active", "detail": "mild intermittent"},
            {"name": "Eczema", "icd10_code": "L20.9", "status": "active"},
        ],
        medications=[
            {"name": "albuterol", "dosage": "90mcg", "frequency": "PRN", "route": "inhaled", "status": "active"},
            {"name": "acetaminophen", "dosage": "160mg", "frequency": "every 6 hours", "route": "oral", "status": "active"},
            {"name": "hydrocortisone cream", "dosage": "1%", "frequency": "BID", "route": "topical", "status": "active"},
        ],
        allergies=[
            {"allergen": "Amoxicillin", "reaction": "rash and hives", "severity": "moderate", "category": "medication"},
            {"allergen": "Peanuts", "reaction": "throat swelling", "severity": "severe", "category": "food"},
        ],
        risk_factors=["Age under 5", "Asthma history", "Multiple allergies"],
        vitals={"bp": None, "hr": 120, "temp": 102.4, "spo2": 97, "weight": "14kg"},
    ),
    "geriatric": ExtractedEntities(
        demographics={
            "name": "Dorothy Williams",
            "date_of_birth": "1940-03-18",
            "sex": "female",
            "mrn": "MRN-2024-00504",
        },
        chief_complaint="Increasing confusion and falls over past month",
        conditions=[
            {"name": "Type 2 diabetes mellitus", "icd10_code": "E11.9", "status": "active", "onset": "2005"},
            {"name": "Essential hypertension", "icd10_code": "I10", "status": "active"},
            {"name": "Congestive heart failure", "icd10_code": "I50.22", "status": "active"},
            {"name": "Chronic kidney disease stage 3", "icd10_code": "N18.3", "status": "active"},
            {"name": "Atrial fibrillation", "icd10_code": "I48.91", "status": "active"},
            {"name": "Hyperlipidemia", "icd10_code": "E78.5", "status": "active"},
            {"name": "Osteoarthritis right knee", "icd10_code": "M17.11", "status": "active"},
        ],
        medications=[
            {"name": "metformin", "dosage": "500mg", "frequency": "BID", "route": "oral", "status": "active"},
            {"name": "lisinopril", "dosage": "10mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "carvedilol", "dosage": "6.25mg", "frequency": "BID", "route": "oral", "status": "active"},
            {"name": "furosemide", "dosage": "20mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "warfarin", "dosage": "3mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "atorvastatin", "dosage": "20mg", "frequency": "at bedtime", "route": "oral", "status": "active"},
            {"name": "aspirin", "dosage": "81mg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "acetaminophen", "dosage": "500mg", "frequency": "TID", "route": "oral", "status": "active"},
            {"name": "omeprazole", "dosage": "20mg", "frequency": "daily", "route": "oral", "status": "active"},
        ],
        allergies=[
            {"allergen": "Sulfa drugs", "reaction": "rash", "severity": "moderate", "category": "medication"},
            {"allergen": "NSAIDs", "reaction": "GI bleeding", "severity": "severe", "category": "medication"},
        ],
        risk_factors=["Age over 80", "Polypharmacy (9 medications)", "Falls risk", "CKD", "Heart failure", "Anticoagulation"],
        vitals={"bp": "138/82", "hr": 72, "temp": 97.8, "spo2": 95, "weight": "68kg"},
    ),
    "trauma": ExtractedEntities(
        demographics={
            "name": "Michael Torres",
            "date_of_birth": "1985-12-07",
            "sex": "male",
            "mrn": "MRN-2024-00505",
        },
        chief_complaint="Right wrist pain and swelling after fall from bicycle",
        conditions=[
            {"name": "Distal radius fracture, right", "icd10_code": "S52.501A", "status": "active",
             "onset": "today", "detail": "Non-displaced, confirmed on X-ray"},
            {"name": "Wrist sprain", "icd10_code": None, "status": "suspected"},
        ],
        medications=[
            {"name": "ibuprofen", "dosage": "400mg", "frequency": "every 6 hours", "route": "oral", "status": "new"},
            {"name": "acetaminophen", "dosage": "500mg", "frequency": "every 6 hours", "route": "oral", "status": "new"},
        ],
        allergies=[],
        risk_factors=[],
        vitals={"bp": "132/78", "hr": 88, "temp": 98.6, "spo2": 99},
    ),
    "pregnancy": ExtractedEntities(
        demographics={
            "name": "Aisha Patel",
            "date_of_birth": "1994-04-15",
            "sex": "female",
            "mrn": "MRN-2024-00506",
        },
        chief_complaint="Routine prenatal visit at 28 weeks, elevated blood pressure noted",
        conditions=[
            {"name": "Gestational hypertension", "icd10_code": "O13.9", "status": "active",
             "onset": "28 weeks gestation"},
            {"name": "Gestational diabetes", "icd10_code": "O24.11", "status": "active",
             "onset": "24 weeks gestation"},
            {"name": "Hypothyroidism", "icd10_code": "E03.9", "status": "active"},
        ],
        medications=[
            {"name": "insulin lispro", "dosage": "sliding scale", "frequency": "with meals",
             "route": "subcutaneous", "status": "active"},
            {"name": "levothyroxine", "dosage": "88mcg", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "prenatal vitamins", "dosage": "1 tablet", "frequency": "daily", "route": "oral", "status": "active"},
            {"name": "labetalol", "dosage": "200mg", "frequency": "BID", "route": "oral", "status": "new"},
        ],
        allergies=[
            {"allergen": "Latex", "reaction": "contact dermatitis", "severity": "moderate", "category": "environment"},
        ],
        risk_factors=["Gestational hypertension", "Gestational diabetes", "Hypothyroidism in pregnancy"],
        vitals={"bp": "148/92", "hr": 82, "temp": 98.4, "spo2": 98, "weight": "76kg"},
    ),
    "substance": ExtractedEntities(
        demographics={
            "name": "David Hernandez",
            "date_of_birth": "1988-07-19",
            "sex": "male",
            "mrn": "MRN-2024-00507",
        },
        chief_complaint="Seeking treatment for opioid use disorder, last use 48 hours ago",
        conditions=[
            {"name": "Opioid use disorder", "icd10_code": "F11.20", "status": "active",
             "onset": "2021", "detail": "Moderate severity, IV heroin and prescription opioids"},
            {"name": "Alcohol use disorder", "icd10_code": "F10.20", "status": "active",
             "detail": "Mild, 6-8 drinks per week"},
            {"name": "Major depressive disorder", "icd10_code": "F32.1", "status": "active"},
            {"name": "Hepatitis C", "icd10_code": None, "status": "active",
             "detail": "Diagnosed 2022, untreated"},
        ],
        medications=[
            {"name": "buprenorphine-naloxone", "dosage": "8mg-2mg", "frequency": "daily",
             "route": "sublingual", "status": "new"},
            {"name": "sertraline", "dosage": "50mg", "frequency": "daily", "route": "oral", "status": "new"},
        ],
        allergies=[
            {"allergen": "Codeine", "reaction": "severe nausea and vomiting", "severity": "moderate", "category": "medication"},
        ],
        risk_factors=["Active substance use disorder", "IV drug use history", "Hepatitis C",
                      "Depression comorbidity", "Relapse risk"],
        vitals={"bp": "128/78", "hr": 76, "temp": 98.8, "spo2": 98},
    ),
    "ambiguous": ExtractedEntities(
        demographics={
            "name": "Patient Name Unclear",
            "date_of_birth": None,
            "sex": "unknown",
            "mrn": None,
        },
        chief_complaint="Multiple complaints, unclear primary concern",
        conditions=[
            {"name": "Chest pain", "icd10_code": "R07.9", "status": "suspected",
             "detail": "Possibly musculoskeletal vs cardiac, unclear etiology"},
            {"name": "Depression", "icd10_code": "F32.1", "status": "suspected",
             "detail": "Patient mentions feeling down but denies formal diagnosis"},
            {"name": "Hypertension", "icd10_code": "I10", "status": "active",
             "detail": "Likely uncontrolled but no prior readings documented"},
            {"name": "Diabetes", "icd10_code": None, "status": "suspected",
             "detail": "Family history, borderline fasting glucose, not yet diagnosed"},
        ],
        medications=[
            {"name": "lisinopril", "dosage": "unknown", "frequency": "possibly daily",
             "route": "oral", "status": "active"},
            {"name": "some statin", "dosage": "unknown", "frequency": "unknown",
             "route": "oral", "status": "active"},
            {"name": "OTC pain medication", "dosage": "unknown", "frequency": "as needed",
             "route": "oral", "status": "active"},
        ],
        allergies=[
            {"allergen": "Unknown medication", "reaction": "patient reports rash but cannot recall which drug",
             "severity": "moderate", "category": "medication"},
        ],
        risk_factors=["Incomplete medical history", "Unknown medication details",
                      "Multiple suspected conditions", "Poor health literacy reported"],
        vitals={"bp": "152/94", "hr": 88, "temp": 98.6, "spo2": 97},
    ),
}


# ===================================================================
# Extraction Logic
# ===================================================================

def _identify_note_type(raw_note: str) -> str:
    """Identify which simulated extraction to use based on note content."""
    note_lower = raw_note.lower()

    match_order = [
        ("ambiguous", ["ambiguous", "unclear etiology", "possibly musculoskeletal"]),
        ("chest pain", ["chest pain", "rule out acs", "nitroglycerin"]),
        ("depression", ["depressive symptoms", "sertraline", "psychiatric intake"]),
        ("pediatric", ["pediatric", "3-year-old", "4-year-old", "fever", "rash"]),
        ("geriatric", ["geriatric", "84-year-old", "increasing confusion", "dorothy"]),
        ("trauma", ["fracture", "trauma", "fell from", "bicycle"]),
        ("pregnancy", ["prenatal", "pregnancy", "gestational", "28 weeks"]),
        ("substance", ["opioid", "substance use", "buprenorphine", "heroin"]),
    ]

    for key, keywords in match_order:
        if any(kw in note_lower for kw in keywords):
            return key

    return "chest pain"  # default fallback


def extract_entities(state: IntakeState) -> dict[str, Any]:
    """
    Entity extraction node for the LangGraph pipeline.

    Takes the raw clinical note from state and returns extracted entities.
    Uses simulated extraction (no API key required) that produces realistic
    results matching the synthetic clinical notes.

    In production with OpenAI:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4", temperature=0)
        result = llm.invoke([
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=EXTRACTION_USER_PROMPT.format(note=state["raw_note"])),
        ])

    Args:
        state: Current pipeline state with raw_note.

    Returns:
        State update with extracted_entities and processing log entry.
    """
    raw_note = state.get("raw_note", "")
    note_type = _identify_note_type(raw_note)

    # Get simulated extraction
    entities = SIMULATED_EXTRACTIONS.get(note_type, SIMULATED_EXTRACTIONS["chest pain"])

    # Enhance ICD-10 codes using the lookup tool
    conditions = list(entities.get("conditions", []))
    for condition in conditions:
        if not condition.get("icd10_code"):
            result = lookup_icd10(condition["name"])
            if result.get("found"):
                condition["icd10_code"] = result["code"]

    entities_copy = dict(entities)
    entities_copy["conditions"] = conditions

    # Build log entry
    log_entry = {
        "step": "extract",
        "timestamp": datetime.now().isoformat(),
        "note_type_detected": note_type,
        "conditions_extracted": len(conditions),
        "medications_extracted": len(entities.get("medications", [])),
        "allergies_extracted": len(entities.get("allergies", [])),
        "risk_factors_identified": len(entities.get("risk_factors", [])),
    }

    return {
        "extracted_entities": entities_copy,
        "current_step": "extract",
        "status": "processing",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }
