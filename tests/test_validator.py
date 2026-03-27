"""
Unit tests for src/agents/validator.py -- FHIR validation agent
and resource builders.
"""

from __future__ import annotations

import pytest

from src.state import create_initial_state, ExtractedEntities
from src.agents.extractor import extract_entities
from src.agents.validator import (
    validate_entities,
    _build_patient_resource,
    _build_condition_resource,
    _build_medication_resource,
    _build_allergy_resource,
)
from src.tools import validate_fhir_resource


# ===================================================================
# Resource Builder Tests
# ===================================================================

class TestBuildPatientResource:
    """Tests for Patient resource construction."""

    def test_basic_patient(self, sample_demographics):
        patient = _build_patient_resource(sample_demographics)
        assert patient["resourceType"] == "Patient"
        assert patient["name"][0]["family"] == "Morrison"
        assert patient["name"][0]["given"] == ["James"]
        assert patient["gender"] == "male"
        assert patient["birthDate"] == "1966-05-14"

    def test_patient_with_mrn(self, sample_demographics):
        patient = _build_patient_resource(sample_demographics)
        assert "identifier" in patient
        assert patient["identifier"][0]["value"] == "MRN-2024-00501"

    def test_patient_without_mrn(self):
        demographics = {"name": "Jane Doe", "sex": "female"}
        patient = _build_patient_resource(demographics)
        assert "identifier" not in patient

    def test_patient_without_dob(self):
        demographics = {"name": "Jane Doe", "sex": "female"}
        patient = _build_patient_resource(demographics)
        assert "birthDate" not in patient

    def test_patient_gender_mapping(self):
        for sex_input, expected_gender in [("male", "male"), ("female", "female"), ("m", "male"), ("f", "female"), ("other", "unknown")]:
            demographics = {"name": "Test", "sex": sex_input}
            patient = _build_patient_resource(demographics)
            assert patient["gender"] == expected_gender, f"Failed for {sex_input}"

    def test_patient_single_name(self):
        demographics = {"name": "Madonna", "sex": "female"}
        patient = _build_patient_resource(demographics)
        # Single name should map family to "Unknown" and given to ["Madonna"]
        assert patient["name"][0]["family"] == "Unknown"

    def test_patient_has_id(self, sample_demographics):
        patient = _build_patient_resource(sample_demographics)
        assert "id" in patient
        assert patient["id"].startswith("patient-")

    def test_built_patient_passes_validation(self, sample_demographics):
        patient = _build_patient_resource(sample_demographics)
        result = validate_fhir_resource("Patient", patient)
        assert result["valid"] is True


class TestBuildConditionResource:
    """Tests for Condition resource construction."""

    def test_active_condition(self):
        condition = {"name": "Diabetes", "icd10_code": "E11.9", "status": "active"}
        resource = _build_condition_resource(condition, "Patient/123")
        assert resource["resourceType"] == "Condition"
        assert resource["subject"]["reference"] == "Patient/123"
        assert resource["code"]["text"] == "Diabetes"

    def test_condition_with_icd10(self):
        condition = {"name": "Diabetes", "icd10_code": "E11.9", "status": "active"}
        resource = _build_condition_resource(condition, "Patient/123")
        assert "coding" in resource["code"]
        assert resource["code"]["coding"][0]["code"] == "E11.9"
        assert resource["code"]["coding"][0]["system"] == "http://hl7.org/fhir/sid/icd-10-cm"

    def test_condition_without_icd10(self):
        condition = {"name": "Insomnia", "icd10_code": None, "status": "active"}
        resource = _build_condition_resource(condition, "Patient/123")
        assert "coding" not in resource["code"]
        assert resource["code"]["text"] == "Insomnia"

    def test_suspected_condition_verification_status(self):
        condition = {"name": "CAD", "icd10_code": "I25.10", "status": "suspected"}
        resource = _build_condition_resource(condition, "Patient/123")
        ver_status = resource["verificationStatus"]["coding"][0]["code"]
        assert ver_status == "provisional"

    def test_resolved_condition_clinical_status(self):
        condition = {"name": "Pneumonia", "icd10_code": "J18.9", "status": "resolved"}
        resource = _build_condition_resource(condition, "Patient/123")
        clinical_status = resource["clinicalStatus"]["coding"][0]["code"]
        assert clinical_status == "resolved"

    def test_ruled_out_condition(self):
        condition = {"name": "MI", "status": "ruled_out"}
        resource = _build_condition_resource(condition, "Patient/123")
        ver_status = resource["verificationStatus"]["coding"][0]["code"]
        assert ver_status == "refuted"
        clinical_status = resource["clinicalStatus"]["coding"][0]["code"]
        assert clinical_status == "inactive"

    def test_condition_with_year_onset(self):
        condition = {"name": "Diabetes", "icd10_code": "E11.9", "status": "active", "onset": "2015"}
        resource = _build_condition_resource(condition, "Patient/123")
        assert resource["onsetDateTime"] == "2015-01-01"

    def test_condition_with_string_onset(self):
        condition = {"name": "Pain", "status": "active", "onset": "3 days ago"}
        resource = _build_condition_resource(condition, "Patient/123")
        assert resource["onsetString"] == "3 days ago"

    def test_condition_with_detail(self):
        condition = {"name": "Pain", "status": "active", "detail": "Rule out ACS"}
        resource = _build_condition_resource(condition, "Patient/123")
        assert resource["note"][0]["text"] == "Rule out ACS"

    def test_built_condition_passes_validation(self):
        condition = {"name": "Diabetes", "icd10_code": "E11.9", "status": "active"}
        resource = _build_condition_resource(condition, "Patient/123")
        result = validate_fhir_resource("Condition", resource)
        assert result["valid"] is True


class TestBuildMedicationResource:
    """Tests for MedicationStatement resource construction."""

    def test_active_medication(self):
        med = {"name": "metformin", "dosage": "1000mg", "frequency": "BID", "route": "oral", "status": "active"}
        resource = _build_medication_resource(med, "Patient/123")
        assert resource["resourceType"] == "MedicationStatement"
        assert resource["status"] == "active"
        assert resource["medicationCodeableConcept"]["text"] == "metformin"

    def test_medication_dosage_text(self):
        med = {"name": "metformin", "dosage": "1000mg", "frequency": "BID", "route": "oral", "status": "active"}
        resource = _build_medication_resource(med, "Patient/123")
        assert resource["dosage"][0]["text"] == "1000mg oral BID"

    def test_medication_route_coding(self):
        med = {"name": "metformin", "dosage": "500mg", "route": "oral", "status": "active"}
        resource = _build_medication_resource(med, "Patient/123")
        route_coding = resource["dosage"][0]["route"]["coding"][0]
        assert route_coding["system"] == "http://snomed.info/sct"
        assert route_coding["code"] == "26643006"

    def test_new_medication_status(self):
        med = {"name": "nitroglycerin", "status": "new"}
        resource = _build_medication_resource(med, "Patient/123")
        assert resource["status"] == "intended"

    def test_discontinued_medication_status(self):
        med = {"name": "aspirin", "status": "discontinued"}
        resource = _build_medication_resource(med, "Patient/123")
        assert resource["status"] == "stopped"

    def test_sublingual_route(self):
        med = {"name": "nitroglycerin", "route": "sublingual", "status": "active"}
        resource = _build_medication_resource(med, "Patient/123")
        route_coding = resource["dosage"][0]["route"]["coding"][0]
        assert route_coding["code"] == "37839007"

    def test_built_medication_passes_validation(self):
        med = {"name": "metformin", "dosage": "1000mg", "route": "oral", "status": "active"}
        resource = _build_medication_resource(med, "Patient/123")
        result = validate_fhir_resource("MedicationStatement", resource)
        assert result["valid"] is True


class TestBuildAllergyResource:
    """Tests for AllergyIntolerance resource construction."""

    def test_severe_allergy(self):
        allergy = {"allergen": "Penicillin", "reaction": "anaphylaxis", "severity": "life-threatening", "category": "medication"}
        resource = _build_allergy_resource(allergy, "Patient/123")
        assert resource["resourceType"] == "AllergyIntolerance"
        assert resource["code"]["text"] == "Penicillin"
        assert resource["criticality"] == "high"

    def test_mild_allergy(self):
        allergy = {"allergen": "Shellfish", "reaction": "hives", "severity": "mild", "category": "food"}
        resource = _build_allergy_resource(allergy, "Patient/123")
        assert resource["criticality"] == "low"

    def test_allergy_patient_reference(self):
        allergy = {"allergen": "Penicillin", "reaction": "rash", "severity": "moderate", "category": "medication"}
        resource = _build_allergy_resource(allergy, "Patient/123")
        assert resource["patient"]["reference"] == "Patient/123"

    def test_allergy_category(self):
        allergy = {"allergen": "Peanuts", "severity": "severe", "category": "food"}
        resource = _build_allergy_resource(allergy, "Patient/123")
        assert resource["category"] == ["food"]

    def test_allergy_reaction(self):
        allergy = {"allergen": "Penicillin", "reaction": "anaphylaxis", "severity": "severe", "category": "medication"}
        resource = _build_allergy_resource(allergy, "Patient/123")
        assert resource["reaction"][0]["description"] == "anaphylaxis"
        assert resource["reaction"][0]["severity"] == "severe"

    def test_built_allergy_passes_validation(self):
        allergy = {"allergen": "Penicillin", "reaction": "anaphylaxis", "severity": "severe", "category": "medication"}
        resource = _build_allergy_resource(allergy, "Patient/123")
        result = validate_fhir_resource("AllergyIntolerance", resource)
        assert result["valid"] is True


# ===================================================================
# Validation Node Tests
# ===================================================================

class TestValidateEntities:
    """Tests for the validate_entities pipeline node."""

    def test_returns_fhir_resources(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        assert "fhir_resources" in result
        assert len(result["fhir_resources"]) > 0

    def test_patient_is_first_resource(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        resources = result["fhir_resources"]
        assert resources[0]["resource_type"] == "Patient"

    def test_all_resources_have_valid_flag(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        for fr in result["fhir_resources"]:
            assert "valid" in fr

    def test_validation_passed_flag(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        assert "validation_passed" in result
        assert isinstance(result["validation_passed"], bool)

    def test_chest_pain_passes_validation(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        assert result["validation_passed"] is True

    def test_resource_count_matches_entities(self, state_after_extraction):
        entities = state_after_extraction["extracted_entities"]
        expected_count = (
            1  # Patient
            + len(entities["conditions"])
            + len(entities["medications"])
            + len(entities["allergies"])
        )
        result = validate_entities(state_after_extraction)
        assert len(result["fhir_resources"]) == expected_count

    def test_returns_processing_log(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        log_entry = result["processing_log"][-1]
        assert log_entry["step"] == "validate"
        assert "resources_created" in log_entry
        assert "all_valid" in log_entry

    def test_condition_resources_have_correct_type(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        condition_resources = [r for r in result["fhir_resources"] if r["resource_type"] == "Condition"]
        assert len(condition_resources) == len(state_after_extraction["extracted_entities"]["conditions"])

    def test_medication_resources_have_correct_type(self, state_after_extraction):
        result = validate_entities(state_after_extraction)
        med_resources = [r for r in result["fhir_resources"] if r["resource_type"] == "MedicationStatement"]
        assert len(med_resources) == len(state_after_extraction["extracted_entities"]["medications"])
