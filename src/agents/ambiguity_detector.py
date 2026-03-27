"""
Ambiguity Detection Agent.

Analyzes extracted clinical data and validation results to identify
ambiguities, conflicts, and areas of uncertainty. Assigns an ambiguity
score and flags cases that need human review.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..state import IntakeState, Ambiguity
from ..tools import check_drug_interactions


# ===================================================================
# Ambiguity Detection Patterns
# ===================================================================

AMBIGUOUS_LANGUAGE_PATTERNS: list[dict[str, str]] = [
    {"pattern": "rule out", "severity": "medium",
     "description": "Differential diagnosis language -- condition not confirmed"},
    {"pattern": "possibly", "severity": "medium",
     "description": "Uncertain diagnosis"},
    {"pattern": "likely", "severity": "low",
     "description": "Probable but not confirmed"},
    {"pattern": "cannot exclude", "severity": "high",
     "description": "Serious condition cannot be ruled out"},
    {"pattern": "unclear etiology", "severity": "medium",
     "description": "Cause of condition is unknown"},
    {"pattern": "uncertain", "severity": "medium",
     "description": "General uncertainty in clinical findings"},
    {"pattern": "differential includes", "severity": "medium",
     "description": "Multiple possible diagnoses"},
    {"pattern": "equivocal", "severity": "medium",
     "description": "Test results are ambiguous"},
    {"pattern": "borderline", "severity": "low",
     "description": "Values at the boundary of normal/abnormal"},
    {"pattern": "suspected", "severity": "medium",
     "description": "Suspected but unconfirmed condition"},
    {"pattern": "probable", "severity": "low",
     "description": "Likely but requires confirmation"},
    {"pattern": "question of", "severity": "medium",
     "description": "Diagnostic uncertainty"},
]


# ===================================================================
# Detection Logic
# ===================================================================

def _check_ambiguous_language(raw_note: str) -> list[Ambiguity]:
    """Check the raw note for ambiguous clinical language."""
    ambiguities: list[Ambiguity] = []
    note_lower = raw_note.lower()

    for pattern in AMBIGUOUS_LANGUAGE_PATTERNS:
        if pattern["pattern"] in note_lower:
            # Find the surrounding context
            idx = note_lower.index(pattern["pattern"])
            start = max(0, idx - 40)
            end = min(len(raw_note), idx + len(pattern["pattern"]) + 40)
            context = raw_note[start:end].strip()

            ambiguities.append(Ambiguity(
                field="raw_note",
                description=f"Ambiguous language: '{pattern['pattern']}' -- {pattern['description']}",
                severity=pattern["severity"],
                suggestion="Verify with clinician whether this condition is confirmed or suspected",
                source_text=context,
            ))

    return ambiguities


def _check_missing_data(entities: dict[str, Any]) -> list[Ambiguity]:
    """Check for missing critical data in extracted entities."""
    ambiguities: list[Ambiguity] = []

    # Check demographics
    demographics = entities.get("demographics", {})
    if not demographics.get("name") or demographics.get("name") == "Unknown":
        ambiguities.append(Ambiguity(
            field="demographics.name",
            description="Patient name is missing or unclear",
            severity="high",
            suggestion="Verify patient identity from source records",
            source_text="",
        ))

    if not demographics.get("date_of_birth"):
        ambiguities.append(Ambiguity(
            field="demographics.date_of_birth",
            description="Date of birth is missing",
            severity="medium",
            suggestion="Required for FHIR Patient resource; obtain from registration",
            source_text="",
        ))

    if not demographics.get("mrn"):
        ambiguities.append(Ambiguity(
            field="demographics.mrn",
            description="Medical record number is missing",
            severity="low",
            suggestion="MRN needed for patient matching",
            source_text="",
        ))

    # Check conditions without ICD-10 codes
    for i, condition in enumerate(entities.get("conditions", [])):
        if not condition.get("icd10_code"):
            ambiguities.append(Ambiguity(
                field=f"conditions[{i}].icd10_code",
                description=f"No ICD-10 code for: {condition.get('name', 'unknown')}",
                severity="medium",
                suggestion="Assign ICD-10 code manually or verify condition name",
                source_text=condition.get("name", ""),
            ))

    # Check medications without dosage
    for i, med in enumerate(entities.get("medications", [])):
        if not med.get("dosage") or med.get("dosage") == "unknown":
            ambiguities.append(Ambiguity(
                field=f"medications[{i}].dosage",
                description=f"Missing dosage for: {med.get('name', 'unknown')}",
                severity="medium",
                suggestion="Verify dosage with prescribing provider",
                source_text=med.get("name", ""),
            ))

        if not med.get("frequency") or med.get("frequency") == "unknown":
            ambiguities.append(Ambiguity(
                field=f"medications[{i}].frequency",
                description=f"Missing frequency for: {med.get('name', 'unknown')}",
                severity="low",
                suggestion="Verify frequency from prescription records",
                source_text=med.get("name", ""),
            ))

    # Check vague medication names
    for i, med in enumerate(entities.get("medications", [])):
        vague_terms = ["some", "unknown", "OTC", "other", "supplement"]
        if any(term in med.get("name", "").lower() for term in vague_terms):
            ambiguities.append(Ambiguity(
                field=f"medications[{i}].name",
                description=f"Vague medication name: '{med.get('name', '')}'",
                severity="high",
                suggestion="Identify the specific medication name",
                source_text=med.get("name", ""),
            ))

    # Check vague allergy descriptions
    for i, allergy in enumerate(entities.get("allergies", [])):
        if "unknown" in allergy.get("allergen", "").lower():
            ambiguities.append(Ambiguity(
                field=f"allergies[{i}].allergen",
                description="Unknown allergen -- safety risk",
                severity="high",
                suggestion="Identify the specific allergen to prevent adverse events",
                source_text=allergy.get("reaction", ""),
            ))

    return ambiguities


def _check_conflicts(entities: dict[str, Any]) -> list[Ambiguity]:
    """Check for conflicting information in extracted entities."""
    ambiguities: list[Ambiguity] = []

    # Check for medication-allergy conflicts
    allergy_names = {
        a.get("allergen", "").lower()
        for a in entities.get("allergies", [])
    }
    for i, med in enumerate(entities.get("medications", [])):
        med_name = med.get("name", "").lower()
        for allergen in allergy_names:
            if med_name in allergen or allergen in med_name:
                ambiguities.append(Ambiguity(
                    field=f"medications[{i}]",
                    description=(
                        f"SAFETY: Medication '{med['name']}' may conflict with "
                        f"allergy to '{allergen}'"
                    ),
                    severity="high",
                    suggestion="Verify this is intentional and not a prescribing error",
                    source_text=f"{med['name']} / allergy: {allergen}",
                ))

    # Check for drug interactions
    med_names = [m.get("name", "") for m in entities.get("medications", []) if m.get("name")]
    if len(med_names) >= 2:
        interaction_result = check_drug_interactions(med_names)
        for interaction in interaction_result.get("interactions", []):
            severity = "high" if interaction.get("severity") in ("major", "contraindicated") else "medium"
            ambiguities.append(Ambiguity(
                field="medications",
                description=(
                    f"Drug interaction: {interaction['drug_a']} + {interaction['drug_b']} "
                    f"({interaction['severity']}): {interaction['description']}"
                ),
                severity=severity,
                suggestion=interaction.get("action", "Review with pharmacist"),
                source_text=f"{interaction['drug_a']} + {interaction['drug_b']}",
            ))

    # Check for suspected conditions that might affect medication choices
    suspected = [
        c for c in entities.get("conditions", [])
        if c.get("status") in ("suspected", "ruled_out")
    ]
    if suspected:
        condition_names = [c.get("name", "") for c in suspected]
        ambiguities.append(Ambiguity(
            field="conditions",
            description=f"Suspected/unconfirmed conditions: {', '.join(condition_names)}",
            severity="medium",
            suggestion="Confirm or rule out these conditions before finalizing coding",
            source_text=", ".join(condition_names),
        ))

    return ambiguities


def _calculate_ambiguity_score(ambiguities: list[Ambiguity]) -> float:
    """Calculate an overall ambiguity score from individual ambiguities."""
    if not ambiguities:
        return 0.0

    severity_weights = {"low": 0.1, "medium": 0.25, "high": 0.4}
    total_weight = sum(
        severity_weights.get(a.get("severity", "low"), 0.1)
        for a in ambiguities
    )

    # Normalize to 0-1 range (cap at 1.0)
    return min(round(total_weight, 2), 1.0)


# ===================================================================
# Ambiguity Detection Node
# ===================================================================

def detect_ambiguities(state: IntakeState) -> dict[str, Any]:
    """
    Ambiguity detection node for the LangGraph pipeline.

    Analyzes the raw note, extracted entities, and validation results
    to identify ambiguities, conflicts, and missing data. Returns an
    ambiguity score and flags cases above the threshold for human review.

    Args:
        state: Current pipeline state with raw_note, extracted_entities,
               and validation results.

    Returns:
        State update with ambiguities, ambiguity_score, and
        human_review_needed flag.
    """
    raw_note = state.get("raw_note", "")
    entities = state.get("extracted_entities", {})

    # Run all ambiguity checks
    all_ambiguities: list[Ambiguity] = []
    all_ambiguities.extend(_check_ambiguous_language(raw_note))
    all_ambiguities.extend(_check_missing_data(entities))
    all_ambiguities.extend(_check_conflicts(entities))

    # Add ambiguities from validation errors
    for error_group in state.get("validation_errors", []):
        for error_msg in error_group.get("errors", []):
            all_ambiguities.append(Ambiguity(
                field=f"validation ({error_group.get('resource', 'unknown')})",
                description=f"Validation error: {error_msg}",
                severity="medium",
                suggestion="Fix the FHIR resource or verify source data",
                source_text="",
            ))

    # Calculate score
    score = _calculate_ambiguity_score(all_ambiguities)

    # Determine if human review is needed
    REVIEW_THRESHOLD = 0.3
    high_severity_count = sum(
        1 for a in all_ambiguities if a.get("severity") == "high"
    )
    needs_review = score >= REVIEW_THRESHOLD or high_severity_count >= 2

    review_reasons: list[str] = []
    if score >= REVIEW_THRESHOLD:
        review_reasons.append(f"Ambiguity score ({score}) exceeds threshold ({REVIEW_THRESHOLD})")
    if high_severity_count >= 2:
        review_reasons.append(f"{high_severity_count} high-severity ambiguities detected")

    # Summarize high-severity items
    for a in all_ambiguities:
        if a.get("severity") == "high":
            review_reasons.append(f"HIGH: {a.get('description', '')}")

    # Log entry
    log_entry = {
        "step": "ambiguity_detection",
        "timestamp": datetime.now().isoformat(),
        "ambiguities_found": len(all_ambiguities),
        "ambiguity_score": score,
        "high_severity": high_severity_count,
        "human_review_needed": needs_review,
    }

    return {
        "ambiguities": all_ambiguities,
        "ambiguity_score": score,
        "human_review_needed": needs_review,
        "human_review_reasons": review_reasons,
        "current_step": "ambiguity_detection",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }
