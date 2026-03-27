"""
FHIR Validation Agent.

Takes extracted entities and maps them to FHIR R4 resources. Validates
each resource against structural and content requirements, returning
detailed errors and warnings.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from ..state import IntakeState, FHIRResource
from ..tools import validate_fhir_resource, generate_uuid


# ===================================================================
# FHIR Resource Builders
# ===================================================================

def _build_patient_resource(demographics: dict[str, Any]) -> dict[str, Any]:
    """Build a FHIR Patient resource from extracted demographics."""
    name_parts = demographics.get("name", "Unknown").split()
    given = name_parts[:-1] if len(name_parts) > 1 else name_parts
    family = name_parts[-1] if len(name_parts) > 1 else "Unknown"

    sex = demographics.get("sex", "unknown")
    gender_map = {"male": "male", "female": "female", "m": "male", "f": "female"}
    gender = gender_map.get(sex.lower(), "unknown")

    patient: dict[str, Any] = {
        "resourceType": "Patient",
        "id": f"patient-{uuid.uuid4().hex[:8]}",
        "name": [
            {
                "use": "official",
                "family": family,
                "given": given,
            }
        ],
        "gender": gender,
    }

    if demographics.get("date_of_birth"):
        patient["birthDate"] = demographics["date_of_birth"]

    if demographics.get("mrn"):
        patient["identifier"] = [
            {
                "system": "http://hospital.example.org/mrn",
                "value": demographics["mrn"],
            }
        ]

    return patient


def _build_condition_resource(
    condition: dict[str, Any],
    patient_ref: str,
) -> dict[str, Any]:
    """Build a FHIR Condition resource from an extracted condition."""
    # Map status to FHIR clinicalStatus
    status_map = {
        "active": "active",
        "chronic": "active",
        "suspected": "active",
        "resolved": "resolved",
        "ruled_out": "inactive",
    }
    clinical_status_code = status_map.get(
        condition.get("status", "active"), "active"
    )

    # Map status to verificationStatus
    verification_map = {
        "active": "confirmed",
        "chronic": "confirmed",
        "suspected": "provisional",
        "resolved": "confirmed",
        "ruled_out": "refuted",
    }
    verification_code = verification_map.get(
        condition.get("status", "active"), "confirmed"
    )

    fhir_condition: dict[str, Any] = {
        "resourceType": "Condition",
        "id": f"condition-{uuid.uuid4().hex[:8]}",
        "clinicalStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                    "code": clinical_status_code,
                }
            ]
        },
        "verificationStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                    "code": verification_code,
                }
            ]
        },
        "code": {
            "text": condition["name"],
        },
        "subject": {"reference": patient_ref},
    }

    # Add ICD-10 coding if available
    if condition.get("icd10_code"):
        fhir_condition["code"]["coding"] = [
            {
                "system": "http://hl7.org/fhir/sid/icd-10-cm",
                "code": condition["icd10_code"],
                "display": condition["name"],
            }
        ]

    # Add onset if available
    if condition.get("onset"):
        onset = condition["onset"]
        if len(onset) == 4 and onset.isdigit():
            fhir_condition["onsetDateTime"] = f"{onset}-01-01"
        else:
            fhir_condition["onsetString"] = onset

    # Add notes if detail provided
    if condition.get("detail"):
        fhir_condition["note"] = [{"text": condition["detail"]}]

    return fhir_condition


def _build_medication_resource(
    medication: dict[str, Any],
    patient_ref: str,
) -> dict[str, Any]:
    """Build a FHIR MedicationStatement resource from an extracted medication."""
    status_map = {
        "active": "active",
        "discontinued": "stopped",
        "PRN": "active",
        "new": "intended",
    }
    fhir_status = status_map.get(medication.get("status", "active"), "active")

    route_codes: dict[str, dict[str, str]] = {
        "oral": {"code": "26643006", "display": "Oral route"},
        "iv": {"code": "47625008", "display": "Intravenous route"},
        "im": {"code": "78421000", "display": "Intramuscular route"},
        "topical": {"code": "6064005", "display": "Topical route"},
        "inhaled": {"code": "18679011000001101", "display": "Inhalation"},
        "sublingual": {"code": "37839007", "display": "Sublingual route"},
        "subcutaneous": {"code": "34206005", "display": "Subcutaneous route"},
    }

    fhir_med: dict[str, Any] = {
        "resourceType": "MedicationStatement",
        "id": f"medstmt-{uuid.uuid4().hex[:8]}",
        "status": fhir_status,
        "medicationCodeableConcept": {
            "text": medication["name"],
        },
        "subject": {"reference": patient_ref},
    }

    # Build dosage
    dosage_parts: list[str] = []
    if medication.get("dosage"):
        dosage_parts.append(medication["dosage"])
    if medication.get("route"):
        dosage_parts.append(medication["route"])
    if medication.get("frequency"):
        dosage_parts.append(medication["frequency"])

    if dosage_parts:
        dosage_entry: dict[str, Any] = {"text": " ".join(dosage_parts)}

        route = medication.get("route", "").lower()
        if route in route_codes:
            dosage_entry["route"] = {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        **route_codes[route],
                    }
                ]
            }

        fhir_med["dosage"] = [dosage_entry]

    # Add reason if available
    if medication.get("reason"):
        fhir_med["reasonCode"] = [{"text": medication["reason"]}]

    return fhir_med


def _build_allergy_resource(
    allergy: dict[str, Any],
    patient_ref: str,
) -> dict[str, Any]:
    """Build a FHIR AllergyIntolerance resource from an extracted allergy."""
    severity_to_criticality = {
        "mild": "low",
        "moderate": "low",
        "severe": "high",
        "life-threatening": "high",
    }

    category_map = {
        "medication": "medication",
        "food": "food",
        "environment": "environment",
        "biologic": "biologic",
    }

    fhir_allergy: dict[str, Any] = {
        "resourceType": "AllergyIntolerance",
        "id": f"allergy-{uuid.uuid4().hex[:8]}",
        "clinicalStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical",
                    "code": "active",
                }
            ]
        },
        "code": {
            "text": allergy["allergen"],
        },
        "patient": {"reference": patient_ref},
    }

    severity = allergy.get("severity", "")
    if severity in severity_to_criticality:
        fhir_allergy["criticality"] = severity_to_criticality[severity]

    category = allergy.get("category", "")
    if category in category_map:
        fhir_allergy["category"] = [category_map[category]]

    if allergy.get("reaction"):
        fhir_allergy["reaction"] = [
            {
                "description": allergy["reaction"],
                "severity": severity if severity in ("mild", "moderate", "severe") else "moderate",
            }
        ]

    return fhir_allergy


# ===================================================================
# Validation Node
# ===================================================================

def validate_entities(state: IntakeState) -> dict[str, Any]:
    """
    FHIR validation node for the LangGraph pipeline.

    Takes extracted entities from state, maps them to FHIR R4 resources,
    validates each resource, and returns the results.

    Args:
        state: Current pipeline state with extracted_entities.

    Returns:
        State update with fhir_resources, validation_errors, and
        validation_passed flag.
    """
    entities = state.get("extracted_entities", {})
    demographics = entities.get("demographics", {})
    conditions = entities.get("conditions", [])
    medications = entities.get("medications", [])
    allergies = entities.get("allergies", [])

    fhir_resources: list[FHIRResource] = []
    all_errors: list[dict[str, Any]] = []

    # Build and validate Patient
    patient_resource = _build_patient_resource(demographics)
    patient_ref = f"Patient/{patient_resource['id']}"
    patient_validation = validate_fhir_resource("Patient", patient_resource)

    fhir_resources.append(FHIRResource(
        resource_type="Patient",
        resource=patient_resource,
        valid=patient_validation["valid"],
        errors=patient_validation["errors"],
        warnings=patient_validation["warnings"],
    ))

    if patient_validation["errors"]:
        all_errors.append({
            "resource": "Patient",
            "errors": patient_validation["errors"],
        })

    # Build and validate Conditions
    for condition in conditions:
        resource = _build_condition_resource(condition, patient_ref)
        validation = validate_fhir_resource("Condition", resource)

        fhir_resources.append(FHIRResource(
            resource_type="Condition",
            resource=resource,
            valid=validation["valid"],
            errors=validation["errors"],
            warnings=validation["warnings"],
        ))

        if validation["errors"]:
            all_errors.append({
                "resource": f"Condition ({condition['name']})",
                "errors": validation["errors"],
            })

    # Build and validate Medications
    for medication in medications:
        resource = _build_medication_resource(medication, patient_ref)
        validation = validate_fhir_resource("MedicationStatement", resource)

        fhir_resources.append(FHIRResource(
            resource_type="MedicationStatement",
            resource=resource,
            valid=validation["valid"],
            errors=validation["errors"],
            warnings=validation["warnings"],
        ))

        if validation["errors"]:
            all_errors.append({
                "resource": f"MedicationStatement ({medication['name']})",
                "errors": validation["errors"],
            })

    # Build and validate Allergies
    for allergy in allergies:
        resource = _build_allergy_resource(allergy, patient_ref)
        validation = validate_fhir_resource("AllergyIntolerance", resource)

        fhir_resources.append(FHIRResource(
            resource_type="AllergyIntolerance",
            resource=resource,
            valid=validation["valid"],
            errors=validation["errors"],
            warnings=validation["warnings"],
        ))

        if validation["errors"]:
            all_errors.append({
                "resource": f"AllergyIntolerance ({allergy['allergen']})",
                "errors": validation["errors"],
            })

    # Determine if all passed
    all_valid = all(r.get("valid", False) for r in fhir_resources)

    # Log entry
    log_entry = {
        "step": "validate",
        "timestamp": datetime.now().isoformat(),
        "resources_created": len(fhir_resources),
        "resources_valid": sum(1 for r in fhir_resources if r.get("valid")),
        "total_errors": sum(len(e["errors"]) for e in all_errors),
        "all_valid": all_valid,
    }

    return {
        "fhir_resources": fhir_resources,
        "validation_errors": all_errors,
        "validation_passed": all_valid,
        "current_step": "validate",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }
