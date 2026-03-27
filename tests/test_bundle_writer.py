"""
Unit tests for src/agents/bundle_writer.py -- FHIR Bundle assembly.
"""

from __future__ import annotations

import pytest

from src.state import create_initial_state, FHIRResource
from src.agents.bundle_writer import write_bundle, _build_bundle_entry
from src.tools import validate_fhir_resource


# ===================================================================
# Bundle Entry Builder
# ===================================================================

class TestBuildBundleEntry:
    """Tests for individual bundle entry construction."""

    def test_entry_has_full_url(self):
        resource = {"resourceType": "Patient", "id": "p1"}
        entry = _build_bundle_entry(resource)
        assert "fullUrl" in entry
        assert entry["fullUrl"].startswith("urn:uuid:")

    def test_entry_has_resource(self):
        resource = {"resourceType": "Patient", "id": "p1"}
        entry = _build_bundle_entry(resource)
        assert entry["resource"] == resource

    def test_entry_has_request(self):
        resource = {"resourceType": "Patient", "id": "p1"}
        entry = _build_bundle_entry(resource)
        assert entry["request"]["method"] == "POST"
        assert entry["request"]["url"] == "Patient"

    def test_custom_full_url(self):
        resource = {"resourceType": "Patient", "id": "p1"}
        entry = _build_bundle_entry(resource, full_url="urn:uuid:custom-123")
        assert entry["fullUrl"] == "urn:uuid:custom-123"


# ===================================================================
# Bundle Assembly
# ===================================================================

class TestWriteBundle:
    """Tests for the write_bundle pipeline node."""

    def _make_state_with_resources(self, fhir_resources: list[FHIRResource], **kwargs) -> dict:
        state = dict(create_initial_state(raw_note="test"))
        state["fhir_resources"] = fhir_resources
        state["validation_passed"] = True
        state.update(kwargs)
        return state

    def test_bundle_has_required_fields(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        bundle = result["final_bundle"]
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "transaction"
        assert "timestamp" in bundle
        assert "id" in bundle
        assert "entry" in bundle

    def test_patient_is_first_entry(self):
        resources = [
            FHIRResource(resource_type="Condition", resource={"resourceType": "Condition", "id": "c1", "subject": {"reference": "Patient/p1"}, "code": {"text": "Test"}}, valid=True, errors=[], warnings=[]),
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        bundle = result["final_bundle"]
        assert bundle["entry"][0]["resource"]["resourceType"] == "Patient"

    def test_other_resources_reference_patient(self):
        patient = FHIRResource(
            resource_type="Patient",
            resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]},
            valid=True, errors=[], warnings=[],
        )
        condition = FHIRResource(
            resource_type="Condition",
            resource={"resourceType": "Condition", "id": "c1", "subject": {"reference": "Patient/p1"}, "code": {"text": "Test"}},
            valid=True, errors=[], warnings=[],
        )
        state = self._make_state_with_resources([patient, condition])
        result = write_bundle(state)
        bundle = result["final_bundle"]

        patient_full_url = bundle["entry"][0]["fullUrl"]
        condition_subject = bundle["entry"][1]["resource"]["subject"]["reference"]
        assert condition_subject == patient_full_url

    def test_allergy_patient_reference_updated(self):
        patient = FHIRResource(
            resource_type="Patient",
            resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]},
            valid=True, errors=[], warnings=[],
        )
        allergy = FHIRResource(
            resource_type="AllergyIntolerance",
            resource={"resourceType": "AllergyIntolerance", "id": "a1", "patient": {"reference": "Patient/p1"}, "code": {"text": "Penicillin"}},
            valid=True, errors=[], warnings=[],
        )
        state = self._make_state_with_resources([patient, allergy])
        result = write_bundle(state)
        bundle = result["final_bundle"]

        patient_full_url = bundle["entry"][0]["fullUrl"]
        allergy_patient = bundle["entry"][1]["resource"]["patient"]["reference"]
        assert allergy_patient == patient_full_url

    def test_empty_resources_returns_error(self):
        state = self._make_state_with_resources([])
        result = write_bundle(state)
        assert result["status"] == "error"
        assert result["error"] is not None
        assert result["final_bundle"] == {}

    def test_bundle_entry_count(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
            FHIRResource(resource_type="Condition", resource={"resourceType": "Condition", "id": "c1", "subject": {"reference": "P/1"}, "code": {"text": "T"}}, valid=True, errors=[], warnings=[]),
            FHIRResource(resource_type="MedicationStatement", resource={"resourceType": "MedicationStatement", "id": "m1", "status": "active", "subject": {"reference": "P/1"}, "medicationCodeableConcept": {"text": "aspirin"}}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        assert len(result["final_bundle"]["entry"]) == 3

    def test_completed_status(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        assert result["status"] == "completed"

    def test_completed_pending_review_status(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources, human_review_needed=True)
        result = write_bundle(state)
        assert result["status"] == "completed_pending_review"

    def test_bundle_passes_fhir_validation(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
            FHIRResource(resource_type="Condition", resource={"resourceType": "Condition", "id": "c1", "subject": {"reference": "P/1"}, "code": {"text": "T"}}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        bundle = result["final_bundle"]
        validation = validate_fhir_resource("Bundle", bundle)
        assert validation["valid"] is True

    def test_processing_log_entry(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        log_entry = result["processing_log"][-1]
        assert log_entry["step"] == "bundle_writer"
        assert "entries_count" in log_entry
        assert "resource_counts" in log_entry
        assert "bundle_id" in log_entry

    def test_each_entry_has_full_url(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
            FHIRResource(resource_type="Condition", resource={"resourceType": "Condition", "id": "c1", "subject": {"reference": "P/1"}, "code": {"text": "T"}}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        for entry in result["final_bundle"]["entry"]:
            assert "fullUrl" in entry
            assert entry["fullUrl"].startswith("urn:uuid:")

    def test_each_entry_has_request(self):
        resources = [
            FHIRResource(resource_type="Patient", resource={"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}, valid=True, errors=[], warnings=[]),
        ]
        state = self._make_state_with_resources(resources)
        result = write_bundle(state)
        for entry in result["final_bundle"]["entry"]:
            assert entry["request"]["method"] == "POST"
            assert "url" in entry["request"]
