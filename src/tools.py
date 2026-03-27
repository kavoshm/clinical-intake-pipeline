"""
Custom Tools for the Clinical Intake Pipeline.

Provides ICD-10 code lookup, drug interaction checking, and FHIR resource
validation. All tools use synthetic local databases so the pipeline can
run without external services.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# ===================================================================
# Synthetic Databases
# ===================================================================

ICD10_DATABASE: dict[str, dict[str, str]] = {
    "E11.9": {"description": "Type 2 diabetes mellitus without complications", "category": "Endocrine"},
    "E11.21": {"description": "Type 2 diabetes mellitus with diabetic nephropathy", "category": "Endocrine"},
    "E11.65": {"description": "Type 2 diabetes mellitus with hyperglycemia", "category": "Endocrine"},
    "E10.9": {"description": "Type 1 diabetes mellitus without complications", "category": "Endocrine"},
    "I10": {"description": "Essential (primary) hypertension", "category": "Circulatory"},
    "I25.10": {"description": "Atherosclerotic heart disease of native coronary artery", "category": "Circulatory"},
    "I48.91": {"description": "Unspecified atrial fibrillation", "category": "Circulatory"},
    "I50.9": {"description": "Heart failure, unspecified", "category": "Circulatory"},
    "I50.22": {"description": "Chronic systolic (congestive) heart failure", "category": "Circulatory"},
    "R07.9": {"description": "Chest pain, unspecified", "category": "Symptoms"},
    "R07.89": {"description": "Other chest pain", "category": "Symptoms"},
    "J06.9": {"description": "Acute upper respiratory infection, unspecified", "category": "Respiratory"},
    "J18.9": {"description": "Pneumonia, unspecified organism", "category": "Respiratory"},
    "J44.1": {"description": "Chronic obstructive pulmonary disease with acute exacerbation", "category": "Respiratory"},
    "M17.11": {"description": "Primary osteoarthritis, right knee", "category": "Musculoskeletal"},
    "M17.12": {"description": "Primary osteoarthritis, left knee", "category": "Musculoskeletal"},
    "S52.501A": {"description": "Unspecified fracture of the lower end of right radius, initial encounter", "category": "Injury"},
    "S82.001A": {"description": "Unspecified fracture of right patella, initial encounter", "category": "Injury"},
    "F32.1": {"description": "Major depressive disorder, single episode, moderate", "category": "Mental"},
    "F32.2": {"description": "Major depressive disorder, single episode, severe", "category": "Mental"},
    "F33.1": {"description": "Major depressive disorder, recurrent, moderate", "category": "Mental"},
    "F41.1": {"description": "Generalized anxiety disorder", "category": "Mental"},
    "F10.20": {"description": "Alcohol dependence, uncomplicated", "category": "Mental"},
    "F11.20": {"description": "Opioid dependence, uncomplicated", "category": "Mental"},
    "E78.5": {"description": "Hyperlipidemia, unspecified", "category": "Endocrine"},
    "E03.9": {"description": "Hypothyroidism, unspecified", "category": "Endocrine"},
    "N18.3": {"description": "Chronic kidney disease, stage 3 (moderate)", "category": "Genitourinary"},
    "N18.4": {"description": "Chronic kidney disease, stage 4 (severe)", "category": "Genitourinary"},
    "R50.9": {"description": "Fever, unspecified", "category": "Symptoms"},
    "R21": {"description": "Rash and other nonspecific skin eruption", "category": "Symptoms"},
    "O24.11": {"description": "Pre-existing type 2 diabetes mellitus, in pregnancy", "category": "Pregnancy"},
    "O13.9": {"description": "Gestational hypertension, unspecified trimester", "category": "Pregnancy"},
    "O99.320": {"description": "Drug use complicating pregnancy, unspecified trimester", "category": "Pregnancy"},
    "G40.909": {"description": "Epilepsy, unspecified, not intractable, without status epilepticus", "category": "Nervous"},
    "K21.0": {"description": "Gastro-esophageal reflux disease with esophagitis", "category": "Digestive"},
    "J45.20": {"description": "Mild intermittent asthma, uncomplicated", "category": "Respiratory"},
    "L20.9": {"description": "Atopic dermatitis, unspecified", "category": "Skin"},
}

CONDITION_TO_ICD10: dict[str, str] = {
    "type 2 diabetes": "E11.9",
    "type 2 diabetes mellitus": "E11.9",
    "type 1 diabetes": "E10.9",
    "diabetes with nephropathy": "E11.21",
    "diabetic nephropathy": "E11.21",
    "hypertension": "I10",
    "essential hypertension": "I10",
    "high blood pressure": "I10",
    "coronary artery disease": "I25.10",
    "atrial fibrillation": "I48.91",
    "heart failure": "I50.9",
    "congestive heart failure": "I50.22",
    "chest pain": "R07.9",
    "acute chest pain": "R07.89",
    "pneumonia": "J18.9",
    "copd exacerbation": "J44.1",
    "osteoarthritis right knee": "M17.11",
    "osteoarthritis left knee": "M17.12",
    "depression": "F32.1",
    "major depressive disorder": "F32.1",
    "severe depression": "F32.2",
    "recurrent depression": "F33.1",
    "anxiety": "F41.1",
    "generalized anxiety disorder": "F41.1",
    "alcohol use disorder": "F10.20",
    "alcohol dependence": "F10.20",
    "opioid use disorder": "F11.20",
    "opioid dependence": "F11.20",
    "hyperlipidemia": "E78.5",
    "high cholesterol": "E78.5",
    "hypothyroidism": "E03.9",
    "chronic kidney disease stage 3": "N18.3",
    "chronic kidney disease stage 4": "N18.4",
    "ckd stage 3": "N18.3",
    "ckd stage 4": "N18.4",
    "fever": "R50.9",
    "rash": "R21",
    "gestational diabetes": "O24.11",
    "gestational hypertension": "O13.9",
    "epilepsy": "G40.909",
    "gerd": "K21.0",
    "asthma": "J45.20",
    "eczema": "L20.9",
    "atopic dermatitis": "L20.9",
    "fracture": "S52.501A",
    "upper respiratory infection": "J06.9",
    "uri": "J06.9",
}

DRUG_INTERACTIONS: list[dict[str, str]] = [
    {"drug_a": "warfarin", "drug_b": "aspirin", "severity": "major",
     "description": "Increased bleeding risk", "action": "Monitor INR closely"},
    {"drug_a": "warfarin", "drug_b": "ibuprofen", "severity": "major",
     "description": "Increased bleeding risk with NSAIDs", "action": "Avoid combination"},
    {"drug_a": "lisinopril", "drug_b": "potassium chloride", "severity": "major",
     "description": "Risk of hyperkalemia", "action": "Monitor serum potassium"},
    {"drug_a": "lisinopril", "drug_b": "spironolactone", "severity": "major",
     "description": "Risk of hyperkalemia", "action": "Monitor potassium closely"},
    {"drug_a": "metformin", "drug_b": "contrast dye", "severity": "major",
     "description": "Risk of lactic acidosis", "action": "Hold metformin 48h around contrast"},
    {"drug_a": "sertraline", "drug_b": "tramadol", "severity": "major",
     "description": "Risk of serotonin syndrome", "action": "Avoid combination"},
    {"drug_a": "fluoxetine", "drug_b": "tramadol", "severity": "major",
     "description": "Risk of serotonin syndrome", "action": "Avoid combination"},
    {"drug_a": "atorvastatin", "drug_b": "clarithromycin", "severity": "major",
     "description": "CYP3A4 inhibition increases statin levels", "action": "Use azithromycin instead"},
    {"drug_a": "metoprolol", "drug_b": "verapamil", "severity": "major",
     "description": "Risk of severe bradycardia", "action": "Avoid combination"},
    {"drug_a": "lithium", "drug_b": "lisinopril", "severity": "major",
     "description": "ACE inhibitors increase lithium levels", "action": "Monitor lithium levels"},
    {"drug_a": "aspirin", "drug_b": "ibuprofen", "severity": "moderate",
     "description": "NSAIDs reduce antiplatelet effect", "action": "Separate doses by 2+ hours"},
    {"drug_a": "metformin", "drug_b": "alcohol", "severity": "moderate",
     "description": "Increased lactic acidosis risk", "action": "Limit alcohol intake"},
]


# ===================================================================
# Tool Functions
# ===================================================================

def lookup_icd10(condition: str) -> dict[str, Any]:
    """
    Look up the ICD-10-CM code for a clinical condition.

    Args:
        condition: Natural language condition name or ICD-10 code.

    Returns:
        Dictionary with code, description, and match status.
    """
    search = condition.strip().lower()
    upper = condition.strip().upper()

    # Direct code lookup
    if upper in ICD10_DATABASE:
        entry = ICD10_DATABASE[upper]
        return {
            "found": True,
            "code": upper,
            "description": entry["description"],
            "category": entry["category"],
        }

    # Natural language lookup
    if search in CONDITION_TO_ICD10:
        code = CONDITION_TO_ICD10[search]
        entry = ICD10_DATABASE[code]
        return {
            "found": True,
            "code": code,
            "description": entry["description"],
            "category": entry["category"],
        }

    # Partial match
    for alias, code in CONDITION_TO_ICD10.items():
        if search in alias or alias in search:
            entry = ICD10_DATABASE[code]
            return {
                "found": True,
                "code": code,
                "description": entry["description"],
                "category": entry["category"],
                "match_type": "partial",
            }

    return {"found": False, "search_term": condition}


def check_drug_interactions(medications: list[str]) -> dict[str, Any]:
    """
    Check for drug-drug interactions among a list of medications.

    Args:
        medications: List of medication names.

    Returns:
        Dictionary with interactions found and summary.
    """
    normalized = [m.strip().lower() for m in medications]
    found: list[dict[str, str]] = []

    for interaction in DRUG_INTERACTIONS:
        a = interaction["drug_a"].lower()
        b = interaction["drug_b"].lower()
        if a in normalized and b in normalized:
            found.append(interaction)

    return {
        "interactions_found": len(found),
        "medications_checked": medications,
        "interactions": found,
    }


def validate_fhir_resource(
    resource_type: str,
    resource: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate a FHIR R4 resource against structural requirements.

    Args:
        resource_type: Expected FHIR resource type.
        resource: The resource dictionary to validate.

    Returns:
        Dictionary with valid flag, errors, and warnings.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # Check resourceType
    if resource.get("resourceType") != resource_type:
        errors.append(
            f"Expected resourceType '{resource_type}', "
            f"got '{resource.get('resourceType', 'missing')}'"
        )

    # Resource-specific validation
    if resource_type == "Patient":
        errors_p, warnings_p = _validate_patient(resource)
        errors.extend(errors_p)
        warnings.extend(warnings_p)
    elif resource_type == "Condition":
        errors_c, warnings_c = _validate_condition(resource)
        errors.extend(errors_c)
        warnings.extend(warnings_c)
    elif resource_type == "MedicationStatement":
        errors_m, warnings_m = _validate_medication_statement(resource)
        errors.extend(errors_m)
        warnings.extend(warnings_m)
    elif resource_type == "AllergyIntolerance":
        errors_a, warnings_a = _validate_allergy_intolerance(resource)
        errors.extend(errors_a)
        warnings.extend(warnings_a)
    elif resource_type == "Bundle":
        errors_b, warnings_b = _validate_bundle(resource)
        errors.extend(errors_b)
        warnings.extend(warnings_b)

    return {
        "valid": len(errors) == 0,
        "resource_type": resource_type,
        "errors": errors,
        "warnings": warnings,
    }


def generate_uuid() -> str:
    """Generate a UUID for FHIR resource fullUrl."""
    return f"urn:uuid:{uuid.uuid4()}"


# ===================================================================
# Validation Helpers
# ===================================================================

def _validate_patient(resource: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not resource.get("name"):
        errors.append("Patient must have at least one name")
    else:
        for i, name in enumerate(resource.get("name", [])):
            if "family" not in name and "text" not in name:
                warnings.append(f"name[{i}] should have 'family' or 'text'")

    gender = resource.get("gender")
    if gender and gender not in ("male", "female", "other", "unknown"):
        errors.append(f"Invalid gender: '{gender}'")

    birth_date = resource.get("birthDate")
    if birth_date:
        try:
            date.fromisoformat(birth_date)
        except (ValueError, TypeError):
            errors.append(f"Invalid birthDate format: '{birth_date}'")

    return errors, warnings


def _validate_condition(resource: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if "subject" not in resource:
        errors.append("Condition must have 'subject'")

    code = resource.get("code")
    if not code:
        errors.append("Condition must have 'code'")
    elif not code.get("coding") and not code.get("text"):
        errors.append("Condition code must have 'coding' or 'text'")

    clinical_status = resource.get("clinicalStatus", {})
    if clinical_status:
        valid_statuses = {"active", "recurrence", "relapse", "inactive", "remission", "resolved"}
        for coding in clinical_status.get("coding", []):
            if coding.get("code") and coding["code"] not in valid_statuses:
                errors.append(f"Invalid clinicalStatus: '{coding['code']}'")

    return errors, warnings


def _validate_medication_statement(resource: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    valid_statuses = {"active", "completed", "entered-in-error", "intended", "stopped", "on-hold", "unknown", "not-taken"}
    status = resource.get("status")
    if not status:
        errors.append("MedicationStatement must have 'status'")
    elif status not in valid_statuses:
        errors.append(f"Invalid status: '{status}'")

    if "subject" not in resource:
        errors.append("MedicationStatement must have 'subject'")

    if "medicationCodeableConcept" not in resource and "medicationReference" not in resource:
        errors.append("Must have 'medicationCodeableConcept' or 'medicationReference'")

    if "dosage" not in resource:
        warnings.append("MedicationStatement should include dosage")

    return errors, warnings


def _validate_allergy_intolerance(resource: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if "patient" not in resource:
        errors.append("AllergyIntolerance must have 'patient'")

    if "code" not in resource:
        warnings.append("AllergyIntolerance should have 'code'")

    criticality = resource.get("criticality")
    if criticality and criticality not in ("low", "high", "unable-to-assess"):
        errors.append(f"Invalid criticality: '{criticality}'")

    return errors, warnings


def _validate_bundle(resource: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    valid_types = {"document", "message", "transaction", "transaction-response",
                   "batch", "batch-response", "history", "searchset", "collection"}
    bundle_type = resource.get("type")
    if not bundle_type:
        errors.append("Bundle must have 'type'")
    elif bundle_type not in valid_types:
        errors.append(f"Invalid bundle type: '{bundle_type}'")

    entries = resource.get("entry", [])
    if not entries:
        warnings.append("Bundle has no entries")

    for i, entry in enumerate(entries):
        if "resource" not in entry:
            errors.append(f"entry[{i}] missing 'resource'")

    return errors, warnings
