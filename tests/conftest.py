"""
Shared fixtures for the clinical intake pipeline test suite.

Provides reusable test data including sample clinical notes, extracted
entities, FHIR resources, and pre-built pipeline states at various
stages of processing.
"""

from __future__ import annotations

import pytest

from src.state import IntakeState, ExtractedEntities, FHIRResource, Ambiguity, create_initial_state


# ===================================================================
# Sample Clinical Notes
# ===================================================================

SAMPLE_CHEST_PAIN_NOTE = """\
EMERGENCY DEPARTMENT INTAKE
PATIENT: James Morrison, 58M
MRN: MRN-2024-00501
DOB: 1966-05-14

CHIEF COMPLAINT:
Chest pain radiating to left arm, onset 2 hours ago.

PAST MEDICAL HISTORY:
1. Type 2 diabetes mellitus -- diagnosed 2015, on metformin
2. Essential hypertension -- on lisinopril
3. Hyperlipidemia -- on atorvastatin
4. Rule out acute coronary syndrome

CURRENT MEDICATIONS:
1. Metformin 1000mg PO BID
2. Lisinopril 20mg PO daily
3. Atorvastatin 40mg PO at bedtime
4. Aspirin 81mg PO daily
5. Nitroglycerin 0.4mg SL PRN (new)

ALLERGIES:
- Penicillin: anaphylaxis (severe, life-threatening)
"""

SAMPLE_AMBIGUOUS_NOTE = """\
INTAKE NOTE
Patient is a middle-aged individual, name unclear from referral.
Chief Complaint: Multiple complaints, unclear etiology.
Possibly musculoskeletal chest pain, cannot exclude cardiac.
On some blood pressure medication, dosage unknown.
Takes a statin but cannot recall which one.
Uses OTC pain medication as needed.
Allergies: Reports rash from unknown medication.
"""

SAMPLE_MINIMAL_NOTE = """\
PATIENT: Jane Doe, 30F
DOB: 1996-01-15
CHIEF COMPLAINT: Headache for 2 days.
MEDICATIONS: Ibuprofen 400mg PRN.
ALLERGIES: NKDA.
"""


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def chest_pain_note() -> str:
    return SAMPLE_CHEST_PAIN_NOTE


@pytest.fixture
def ambiguous_note() -> str:
    return SAMPLE_AMBIGUOUS_NOTE


@pytest.fixture
def minimal_note() -> str:
    return SAMPLE_MINIMAL_NOTE


@pytest.fixture
def initial_state(chest_pain_note: str) -> IntakeState:
    """A freshly created initial pipeline state with a chest pain note."""
    return create_initial_state(
        raw_note=chest_pain_note,
        note_id="test-chest-pain-001",
        source_file="<test>",
    )


@pytest.fixture
def sample_demographics() -> dict:
    return {
        "name": "James Morrison",
        "date_of_birth": "1966-05-14",
        "sex": "male",
        "mrn": "MRN-2024-00501",
    }


@pytest.fixture
def sample_conditions() -> list[dict]:
    return [
        {"name": "Type 2 diabetes mellitus", "icd10_code": "E11.9", "status": "active"},
        {"name": "Essential hypertension", "icd10_code": "I10", "status": "active"},
        {"name": "Coronary artery disease", "icd10_code": "I25.10", "status": "suspected"},
    ]


@pytest.fixture
def sample_medications() -> list[dict]:
    return [
        {"name": "metformin", "dosage": "1000mg", "frequency": "BID", "route": "oral", "status": "active"},
        {"name": "lisinopril", "dosage": "20mg", "frequency": "daily", "route": "oral", "status": "active"},
        {"name": "aspirin", "dosage": "81mg", "frequency": "daily", "route": "oral", "status": "active"},
    ]


@pytest.fixture
def sample_allergies() -> list[dict]:
    return [
        {"allergen": "Penicillin", "reaction": "anaphylaxis", "severity": "life-threatening", "category": "medication"},
    ]


@pytest.fixture
def sample_extracted_entities(
    sample_demographics: dict,
    sample_conditions: list[dict],
    sample_medications: list[dict],
    sample_allergies: list[dict],
) -> ExtractedEntities:
    return ExtractedEntities(
        demographics=sample_demographics,
        conditions=sample_conditions,
        medications=sample_medications,
        allergies=sample_allergies,
        risk_factors=["Male over 55", "Diabetes", "Hypertension"],
        vitals={"bp": "168/95", "hr": 102, "temp": 98.4, "spo2": 94},
        chief_complaint="Chest pain radiating to left arm",
    )


@pytest.fixture
def state_after_extraction(initial_state: IntakeState, sample_extracted_entities: ExtractedEntities) -> IntakeState:
    """Pipeline state after the extraction step has completed."""
    state = dict(initial_state)
    state["extracted_entities"] = sample_extracted_entities
    state["current_step"] = "extract"
    state["status"] = "processing"
    return state  # type: ignore[return-value]


@pytest.fixture
def sample_fhir_patient() -> dict:
    return {
        "resourceType": "Patient",
        "id": "patient-test-001",
        "name": [{"use": "official", "family": "Morrison", "given": ["James"]}],
        "gender": "male",
        "birthDate": "1966-05-14",
        "identifier": [{"system": "http://hospital.example.org/mrn", "value": "MRN-2024-00501"}],
    }


@pytest.fixture
def sample_fhir_condition() -> dict:
    return {
        "resourceType": "Condition",
        "id": "condition-test-001",
        "clinicalStatus": {
            "coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}],
        },
        "verificationStatus": {
            "coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status", "code": "confirmed"}],
        },
        "code": {
            "coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "E11.9", "display": "Type 2 diabetes mellitus"}],
            "text": "Type 2 diabetes mellitus",
        },
        "subject": {"reference": "Patient/patient-test-001"},
    }


@pytest.fixture
def sample_fhir_medication() -> dict:
    return {
        "resourceType": "MedicationStatement",
        "id": "medstmt-test-001",
        "status": "active",
        "medicationCodeableConcept": {"text": "metformin"},
        "subject": {"reference": "Patient/patient-test-001"},
        "dosage": [{"text": "1000mg oral BID", "route": {"coding": [{"system": "http://snomed.info/sct", "code": "26643006"}]}}],
    }


@pytest.fixture
def sample_fhir_allergy() -> dict:
    return {
        "resourceType": "AllergyIntolerance",
        "id": "allergy-test-001",
        "clinicalStatus": {
            "coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical", "code": "active"}],
        },
        "code": {"text": "Penicillin"},
        "patient": {"reference": "Patient/patient-test-001"},
        "criticality": "high",
        "category": ["medication"],
        "reaction": [{"description": "anaphylaxis", "severity": "severe"}],
    }
