"""
Unit tests for src/tools.py -- ICD-10 lookup, drug interaction
checking, and FHIR resource validation.
"""

from __future__ import annotations

import pytest

from src.tools import (
    lookup_icd10,
    check_drug_interactions,
    validate_fhir_resource,
    generate_uuid,
    ICD10_DATABASE,
    CONDITION_TO_ICD10,
    DRUG_INTERACTIONS,
)


# ===================================================================
# ICD-10 Lookup
# ===================================================================

class TestLookupICD10:
    """Tests for the ICD-10 code lookup tool."""

    def test_direct_code_lookup(self):
        result = lookup_icd10("E11.9")
        assert result["found"] is True
        assert result["code"] == "E11.9"
        assert "diabetes" in result["description"].lower()

    def test_direct_code_lookup_case_insensitive(self):
        result = lookup_icd10("e11.9")
        # The upper-casing should handle this
        assert result["found"] is True
        assert result["code"] == "E11.9"

    def test_natural_language_lookup_exact(self):
        result = lookup_icd10("hypertension")
        assert result["found"] is True
        assert result["code"] == "I10"

    def test_natural_language_lookup_variant(self):
        result = lookup_icd10("high blood pressure")
        assert result["found"] is True
        assert result["code"] == "I10"

    def test_partial_match(self):
        result = lookup_icd10("type 2 diabetes with complications")
        assert result["found"] is True
        assert result.get("match_type") == "partial" or result["code"].startswith("E11")

    def test_not_found(self):
        result = lookup_icd10("alien abduction syndrome")
        assert result["found"] is False
        assert "search_term" in result

    def test_returns_category(self):
        result = lookup_icd10("depression")
        assert result["found"] is True
        assert "category" in result
        assert result["category"] == "Mental"

    def test_all_database_codes_have_descriptions(self):
        """Every entry in ICD10_DATABASE must have description and category."""
        for code, entry in ICD10_DATABASE.items():
            assert "description" in entry, f"Missing description for {code}"
            assert "category" in entry, f"Missing category for {code}"

    def test_all_condition_aliases_map_to_valid_codes(self):
        """Every alias in CONDITION_TO_ICD10 must map to a code in ICD10_DATABASE."""
        for alias, code in CONDITION_TO_ICD10.items():
            assert code in ICD10_DATABASE, f"Alias '{alias}' maps to {code} which is not in ICD10_DATABASE"

    def test_empty_input(self):
        """Empty string may match a partial alias; verify it returns a result dict."""
        result = lookup_icd10("")
        assert isinstance(result, dict)
        assert "found" in result

    def test_whitespace_handling(self):
        result = lookup_icd10("  hypertension  ")
        assert result["found"] is True
        assert result["code"] == "I10"


# ===================================================================
# Drug Interaction Checking
# ===================================================================

class TestCheckDrugInteractions:
    """Tests for the drug interaction detection tool."""

    def test_known_interaction_warfarin_aspirin(self):
        result = check_drug_interactions(["warfarin", "aspirin"])
        assert result["interactions_found"] == 1
        assert result["interactions"][0]["severity"] == "major"
        assert "bleeding" in result["interactions"][0]["description"].lower()

    def test_known_interaction_sertraline_tramadol(self):
        result = check_drug_interactions(["sertraline", "tramadol"])
        assert result["interactions_found"] == 1
        assert "serotonin" in result["interactions"][0]["description"].lower()

    def test_no_interactions(self):
        result = check_drug_interactions(["metformin", "atorvastatin"])
        assert result["interactions_found"] == 0
        assert result["interactions"] == []

    def test_multiple_interactions(self):
        """Geriatric patient on warfarin + aspirin should flag interaction."""
        result = check_drug_interactions(["warfarin", "aspirin", "lisinopril"])
        assert result["interactions_found"] >= 1

    def test_case_insensitive(self):
        result = check_drug_interactions(["Warfarin", "ASPIRIN"])
        assert result["interactions_found"] == 1

    def test_empty_list(self):
        result = check_drug_interactions([])
        assert result["interactions_found"] == 0

    def test_single_medication(self):
        result = check_drug_interactions(["warfarin"])
        assert result["interactions_found"] == 0

    def test_returns_medications_checked(self):
        meds = ["metformin", "lisinopril"]
        result = check_drug_interactions(meds)
        assert result["medications_checked"] == meds

    def test_interaction_database_completeness(self):
        """Each interaction entry must have all required fields."""
        required_fields = {"drug_a", "drug_b", "severity", "description", "action"}
        for i, interaction in enumerate(DRUG_INTERACTIONS):
            for field in required_fields:
                assert field in interaction, f"Interaction [{i}] missing field '{field}'"

    def test_interaction_count(self):
        """Verify the documented 12 interactions exist."""
        assert len(DRUG_INTERACTIONS) == 12


# ===================================================================
# FHIR Resource Validation
# ===================================================================

class TestValidateFHIRResource:
    """Tests for FHIR resource validation."""

    # -- Patient validation --

    def test_valid_patient(self, sample_fhir_patient):
        result = validate_fhir_resource("Patient", sample_fhir_patient)
        assert result["valid"] is True
        assert result["errors"] == []

    def test_patient_missing_name(self):
        patient = {"resourceType": "Patient", "gender": "male"}
        result = validate_fhir_resource("Patient", patient)
        assert result["valid"] is False
        assert any("name" in e.lower() for e in result["errors"])

    def test_patient_invalid_gender(self):
        patient = {"resourceType": "Patient", "name": [{"family": "Doe"}], "gender": "invalid"}
        result = validate_fhir_resource("Patient", patient)
        assert result["valid"] is False
        assert any("gender" in e.lower() for e in result["errors"])

    def test_patient_invalid_birth_date(self):
        patient = {"resourceType": "Patient", "name": [{"family": "Doe"}], "birthDate": "not-a-date"}
        result = validate_fhir_resource("Patient", patient)
        assert result["valid"] is False
        assert any("birthdate" in e.lower() for e in result["errors"])

    def test_patient_wrong_resource_type(self):
        patient = {"resourceType": "Condition", "name": [{"family": "Doe"}]}
        result = validate_fhir_resource("Patient", patient)
        assert result["valid"] is False
        assert any("resourcetype" in e.lower() for e in result["errors"])

    # -- Condition validation --

    def test_valid_condition(self, sample_fhir_condition):
        result = validate_fhir_resource("Condition", sample_fhir_condition)
        assert result["valid"] is True

    def test_condition_missing_subject(self):
        condition = {
            "resourceType": "Condition",
            "code": {"text": "Diabetes"},
        }
        result = validate_fhir_resource("Condition", condition)
        assert result["valid"] is False
        assert any("subject" in e.lower() for e in result["errors"])

    def test_condition_missing_code(self):
        condition = {
            "resourceType": "Condition",
            "subject": {"reference": "Patient/1"},
        }
        result = validate_fhir_resource("Condition", condition)
        assert result["valid"] is False
        assert any("code" in e.lower() for e in result["errors"])

    def test_condition_invalid_clinical_status(self):
        condition = {
            "resourceType": "Condition",
            "subject": {"reference": "Patient/1"},
            "code": {"text": "Test"},
            "clinicalStatus": {"coding": [{"code": "banana"}]},
        }
        result = validate_fhir_resource("Condition", condition)
        assert result["valid"] is False

    # -- MedicationStatement validation --

    def test_valid_medication_statement(self, sample_fhir_medication):
        result = validate_fhir_resource("MedicationStatement", sample_fhir_medication)
        assert result["valid"] is True

    def test_medication_missing_status(self):
        med = {
            "resourceType": "MedicationStatement",
            "subject": {"reference": "Patient/1"},
            "medicationCodeableConcept": {"text": "aspirin"},
        }
        result = validate_fhir_resource("MedicationStatement", med)
        assert result["valid"] is False
        assert any("status" in e.lower() for e in result["errors"])

    def test_medication_invalid_status(self):
        med = {
            "resourceType": "MedicationStatement",
            "status": "banana",
            "subject": {"reference": "Patient/1"},
            "medicationCodeableConcept": {"text": "aspirin"},
        }
        result = validate_fhir_resource("MedicationStatement", med)
        assert result["valid"] is False

    def test_medication_missing_subject(self):
        med = {
            "resourceType": "MedicationStatement",
            "status": "active",
            "medicationCodeableConcept": {"text": "aspirin"},
        }
        result = validate_fhir_resource("MedicationStatement", med)
        assert result["valid"] is False

    def test_medication_missing_medication_field(self):
        med = {
            "resourceType": "MedicationStatement",
            "status": "active",
            "subject": {"reference": "Patient/1"},
        }
        result = validate_fhir_resource("MedicationStatement", med)
        assert result["valid"] is False

    def test_medication_missing_dosage_warning(self):
        med = {
            "resourceType": "MedicationStatement",
            "status": "active",
            "subject": {"reference": "Patient/1"},
            "medicationCodeableConcept": {"text": "aspirin"},
        }
        result = validate_fhir_resource("MedicationStatement", med)
        assert result["valid"] is True
        assert any("dosage" in w.lower() for w in result["warnings"])

    # -- AllergyIntolerance validation --

    def test_valid_allergy(self, sample_fhir_allergy):
        result = validate_fhir_resource("AllergyIntolerance", sample_fhir_allergy)
        assert result["valid"] is True

    def test_allergy_missing_patient(self):
        allergy = {
            "resourceType": "AllergyIntolerance",
            "code": {"text": "Penicillin"},
        }
        result = validate_fhir_resource("AllergyIntolerance", allergy)
        assert result["valid"] is False
        assert any("patient" in e.lower() for e in result["errors"])

    def test_allergy_invalid_criticality(self):
        allergy = {
            "resourceType": "AllergyIntolerance",
            "patient": {"reference": "Patient/1"},
            "code": {"text": "Penicillin"},
            "criticality": "banana",
        }
        result = validate_fhir_resource("AllergyIntolerance", allergy)
        assert result["valid"] is False

    # -- Bundle validation --

    def test_valid_bundle(self):
        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [
                {"resource": {"resourceType": "Patient"}},
            ],
        }
        result = validate_fhir_resource("Bundle", bundle)
        assert result["valid"] is True

    def test_bundle_missing_type(self):
        bundle = {"resourceType": "Bundle", "entry": []}
        result = validate_fhir_resource("Bundle", bundle)
        assert result["valid"] is False

    def test_bundle_invalid_type(self):
        bundle = {"resourceType": "Bundle", "type": "invalid"}
        result = validate_fhir_resource("Bundle", bundle)
        assert result["valid"] is False

    def test_bundle_entry_missing_resource(self):
        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [{"fullUrl": "urn:uuid:123"}],
        }
        result = validate_fhir_resource("Bundle", bundle)
        assert result["valid"] is False

    def test_empty_bundle_warning(self):
        bundle = {"resourceType": "Bundle", "type": "transaction"}
        result = validate_fhir_resource("Bundle", bundle)
        assert result["valid"] is True
        assert any("no entries" in w.lower() for w in result["warnings"])


# ===================================================================
# UUID Generation
# ===================================================================

class TestGenerateUUID:
    def test_format(self):
        result = generate_uuid()
        assert result.startswith("urn:uuid:")
        assert len(result) > len("urn:uuid:")

    def test_uniqueness(self):
        uuids = {generate_uuid() for _ in range(100)}
        assert len(uuids) == 100
