"""
Unit tests for src/state.py -- IntakeState creation and structure.
"""

from __future__ import annotations

import pytest

from src.state import IntakeState, ExtractedEntities, FHIRResource, Ambiguity, create_initial_state


class TestCreateInitialState:
    """Tests for create_initial_state factory function."""

    def test_returns_typed_dict(self):
        state = create_initial_state(raw_note="Test note")
        assert isinstance(state, dict)

    def test_raw_note_is_stored(self):
        state = create_initial_state(raw_note="Test clinical note content")
        assert state["raw_note"] == "Test clinical note content"

    def test_default_note_id(self):
        state = create_initial_state(raw_note="Test")
        assert state["note_id"] == "note-001"

    def test_custom_note_id(self):
        state = create_initial_state(raw_note="Test", note_id="custom-id")
        assert state["note_id"] == "custom-id"

    def test_default_status(self):
        state = create_initial_state(raw_note="Test")
        assert state["status"] == "new"

    def test_default_step(self):
        state = create_initial_state(raw_note="Test")
        assert state["current_step"] == "start"

    def test_empty_collections_initialized(self):
        state = create_initial_state(raw_note="Test")
        assert state["fhir_resources"] == []
        assert state["validation_errors"] == []
        assert state["ambiguities"] == []
        assert state["processing_log"] == []
        assert state["human_review_reasons"] == []

    def test_numeric_defaults(self):
        state = create_initial_state(raw_note="Test")
        assert state["ambiguity_score"] == 0.0
        assert state["retry_count"] == 0

    def test_boolean_defaults(self):
        state = create_initial_state(raw_note="Test")
        assert state["validation_passed"] is False
        assert state["human_review_needed"] is False

    def test_error_is_none(self):
        state = create_initial_state(raw_note="Test")
        assert state["error"] is None

    def test_extracted_entities_initialized(self):
        state = create_initial_state(raw_note="Test")
        entities = state["extracted_entities"]
        assert entities["demographics"] == {}
        assert entities["conditions"] == []
        assert entities["medications"] == []
        assert entities["allergies"] == []
        assert entities["risk_factors"] == []
        assert entities["chief_complaint"] == ""

    def test_source_file_stored(self):
        state = create_initial_state(raw_note="Test", source_file="/path/to/file.txt")
        assert state["source_file"] == "/path/to/file.txt"


class TestExtractedEntities:
    """Tests for the ExtractedEntities TypedDict structure."""

    def test_total_false_allows_partial(self):
        """ExtractedEntities uses total=False so partial dicts are valid."""
        partial = ExtractedEntities(demographics={"name": "Test"})
        assert partial["demographics"]["name"] == "Test"


class TestFHIRResource:
    """Tests for the FHIRResource TypedDict structure."""

    def test_create_valid_fhir_resource(self):
        fr = FHIRResource(
            resource_type="Patient",
            resource={"resourceType": "Patient"},
            valid=True,
            errors=[],
            warnings=[],
        )
        assert fr["valid"] is True
        assert fr["resource_type"] == "Patient"

    def test_create_invalid_fhir_resource(self):
        fr = FHIRResource(
            resource_type="Condition",
            resource={"resourceType": "Condition"},
            valid=False,
            errors=["Missing subject"],
            warnings=[],
        )
        assert fr["valid"] is False
        assert len(fr["errors"]) == 1


class TestAmbiguity:
    """Tests for the Ambiguity TypedDict structure."""

    def test_create_ambiguity(self):
        amb = Ambiguity(
            field="conditions[0]",
            description="Test ambiguity",
            severity="high",
            suggestion="Review manually",
            source_text="rule out ACS",
        )
        assert amb["severity"] == "high"
        assert amb["field"] == "conditions[0]"
