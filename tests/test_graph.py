"""
Integration tests for src/graph.py -- state graph transitions,
conditional routing, and full pipeline execution.
"""

from __future__ import annotations

import pytest

from src.state import create_initial_state
from src.graph import (
    ClinicalIntakeGraph,
    build_graph,
    should_retry_validation,
    route_after_ambiguity,
    retry_extraction,
    human_review_node,
    auto_approve_node,
)


# ===================================================================
# Conditional Edge Functions
# ===================================================================

class TestShouldRetryValidation:
    """Tests for validation retry routing logic."""

    def test_passes_routes_to_check_ambiguity(self):
        state = {"validation_passed": True, "retry_count": 0}
        assert should_retry_validation(state) == "check_ambiguity"

    def test_fails_with_retries_remaining(self):
        state = {"validation_passed": False, "retry_count": 0}
        assert should_retry_validation(state) == "retry"

    def test_fails_with_one_retry_remaining(self):
        state = {"validation_passed": False, "retry_count": 1}
        assert should_retry_validation(state) == "retry"

    def test_fails_at_max_retries(self):
        state = {"validation_passed": False, "retry_count": 2}
        assert should_retry_validation(state) == "check_ambiguity"

    def test_fails_beyond_max_retries(self):
        state = {"validation_passed": False, "retry_count": 5}
        assert should_retry_validation(state) == "check_ambiguity"

    def test_missing_validation_passed_defaults_false(self):
        state = {"retry_count": 0}
        assert should_retry_validation(state) == "retry"

    def test_missing_retry_count_defaults_zero(self):
        state = {"validation_passed": False}
        assert should_retry_validation(state) == "retry"


class TestRouteAfterAmbiguity:
    """Tests for post-ambiguity routing logic."""

    def test_needs_review_routes_to_human_review(self):
        state = {"human_review_needed": True}
        assert route_after_ambiguity(state) == "human_review"

    def test_no_review_routes_to_write_bundle(self):
        state = {"human_review_needed": False}
        assert route_after_ambiguity(state) == "write_bundle"

    def test_missing_flag_defaults_to_no_review(self):
        state = {}
        assert route_after_ambiguity(state) == "write_bundle"


# ===================================================================
# Node Functions
# ===================================================================

class TestRetryExtraction:
    """Tests for the retry_extraction node."""

    def test_increments_retry_count(self):
        state = {"retry_count": 0, "processing_log": [], "validation_errors": []}
        result = retry_extraction(state)
        assert result["retry_count"] == 1

    def test_increments_from_existing(self):
        state = {"retry_count": 1, "processing_log": [], "validation_errors": []}
        result = retry_extraction(state)
        assert result["retry_count"] == 2

    def test_adds_log_entry(self):
        state = {"retry_count": 0, "processing_log": [], "validation_errors": []}
        result = retry_extraction(state)
        assert len(result["processing_log"]) == 1
        assert result["processing_log"][0]["step"] == "retry_extraction"

    def test_sets_current_step(self):
        state = {"retry_count": 0, "processing_log": [], "validation_errors": []}
        result = retry_extraction(state)
        assert result["current_step"] == "retry_extraction"


class TestHumanReviewNode:
    """Tests for the human_review_node (simulated reviewer)."""

    def test_returns_human_decision(self):
        state = {"ambiguities": [], "human_review_reasons": [], "processing_log": []}
        result = human_review_node(state)
        assert "human_decision" in result
        assert result["human_decision"]["decision"] == "approved_with_notes"

    def test_decision_has_reviewer(self):
        state = {"ambiguities": [], "human_review_reasons": [], "processing_log": []}
        result = human_review_node(state)
        assert "reviewer" in result["human_decision"]

    def test_decision_has_timestamp(self):
        state = {"ambiguities": [], "human_review_reasons": [], "processing_log": []}
        result = human_review_node(state)
        assert "timestamp" in result["human_decision"]

    def test_log_entry_created(self):
        state = {"ambiguities": [], "human_review_reasons": [], "processing_log": []}
        result = human_review_node(state)
        log_entry = result["processing_log"][-1]
        assert log_entry["step"] == "human_review"

    def test_high_severity_ambiguities_resolved(self):
        ambiguities = [
            {"description": "test high issue", "severity": "high"},
            {"description": "test low issue", "severity": "low"},
        ]
        state = {"ambiguities": ambiguities, "human_review_reasons": [], "processing_log": []}
        result = human_review_node(state)
        assert "test high issue" in result["human_decision"]["resolved_ambiguities"]


class TestAutoApproveNode:
    """Tests for the auto_approve_node."""

    def test_returns_auto_approved(self):
        state = {"ambiguity_score": 0.1, "processing_log": []}
        result = auto_approve_node(state)
        assert result["human_decision"]["decision"] == "auto_approved"

    def test_log_entry_created(self):
        state = {"ambiguity_score": 0.1, "processing_log": []}
        result = auto_approve_node(state)
        log_entry = result["processing_log"][-1]
        assert log_entry["step"] == "auto_approve"

    def test_sets_current_step(self):
        state = {"ambiguity_score": 0.1, "processing_log": []}
        result = auto_approve_node(state)
        assert result["current_step"] == "auto_approve"


# ===================================================================
# Graph Construction
# ===================================================================

class TestBuildGraph:
    """Tests for graph construction."""

    def test_returns_clinical_intake_graph(self):
        graph = build_graph()
        assert isinstance(graph, ClinicalIntakeGraph)

    def test_graph_has_all_nodes(self):
        graph = build_graph()
        expected_nodes = {"extract", "validate", "retry_extraction", "check_ambiguity",
                         "human_review", "auto_approve", "write_bundle"}
        assert set(graph.nodes.keys()) == expected_nodes


# ===================================================================
# Full Pipeline Integration Tests
# ===================================================================

class TestPipelineIntegration:
    """End-to-end integration tests for the full pipeline."""

    def test_chest_pain_note_produces_bundle(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note, note_id="test-integration-001")
        result = graph.invoke(state)

        assert "final_bundle" in result
        assert result["final_bundle"]["resourceType"] == "Bundle"
        assert result["final_bundle"]["type"] == "transaction"
        assert len(result["final_bundle"]["entry"]) > 0

    def test_chest_pain_note_status(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        assert "completed" in result["status"]

    def test_chest_pain_note_has_patient_entry(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        entry_types = [e["resource"]["resourceType"] for e in result["final_bundle"]["entry"]]
        assert "Patient" in entry_types
        assert entry_types[0] == "Patient"  # Patient must be first

    def test_chest_pain_note_has_condition_entries(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        entry_types = [e["resource"]["resourceType"] for e in result["final_bundle"]["entry"]]
        assert "Condition" in entry_types

    def test_chest_pain_note_has_medication_entries(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        entry_types = [e["resource"]["resourceType"] for e in result["final_bundle"]["entry"]]
        assert "MedicationStatement" in entry_types

    def test_chest_pain_note_has_allergy_entry(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        entry_types = [e["resource"]["resourceType"] for e in result["final_bundle"]["entry"]]
        assert "AllergyIntolerance" in entry_types

    def test_ambiguous_note_triggers_human_review(self, ambiguous_note):
        graph = build_graph()
        state = create_initial_state(raw_note=ambiguous_note)
        result = graph.invoke(state)
        assert result["human_review_needed"] is True
        assert result["human_decision"]["decision"] == "approved_with_notes"

    def test_processing_log_has_all_steps(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        log_steps = [entry["step"] for entry in result["processing_log"]]
        assert "extract" in log_steps
        assert "validate" in log_steps
        assert "ambiguity_detection" in log_steps
        assert "bundle_writer" in log_steps

    def test_validation_passed(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        result = graph.invoke(state)
        assert result["validation_passed"] is True

    def test_stream_returns_events(self, chest_pain_note):
        graph = build_graph()
        state = create_initial_state(raw_note=chest_pain_note)
        events = graph.stream(state)
        assert len(events) >= 4  # extract, validate, ambiguity, approve/review, bundle
        node_names = [name for name, _ in events]
        assert "extract" in node_names
        assert "validate" in node_names
        assert "check_ambiguity" in node_names
        assert "write_bundle" in node_names

    def test_all_note_types_produce_valid_bundles(self):
        """Integration test: every simulated note type produces a valid bundle."""
        from src.agents.extractor import SIMULATED_EXTRACTIONS

        graph = build_graph()
        # Notes with keywords that trigger each extraction
        note_triggers = {
            "chest pain": "Patient with chest pain and rule out ACS.",
            "depression": "Patient with worsening depressive symptoms and psychiatric intake.",
            "pediatric": "Pediatric patient, 3-year-old with fever and rash.",
            "geriatric": "Geriatric assessment: 84-year-old Dorothy with increasing confusion.",
            "trauma": "Trauma: Patient fell from bicycle with fracture.",
            "pregnancy": "Prenatal visit at 28 weeks with gestational hypertension.",
            "substance": "Patient seeking treatment for opioid use disorder.",
            "ambiguous": "Unclear etiology, possibly musculoskeletal.",
        }

        for note_type, note_text in note_triggers.items():
            state = create_initial_state(raw_note=note_text, note_id=f"test-{note_type}")
            result = graph.invoke(state)

            bundle = result["final_bundle"]
            assert bundle.get("resourceType") == "Bundle", f"Failed for {note_type}"
            assert len(bundle.get("entry", [])) > 0, f"No entries for {note_type}"
            assert "completed" in result["status"], f"Status not completed for {note_type}: {result['status']}"
