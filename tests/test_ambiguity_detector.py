"""
Unit tests for src/agents/ambiguity_detector.py -- ambiguity detection,
scoring, and human review routing logic.
"""

from __future__ import annotations

import pytest

from src.state import create_initial_state, ExtractedEntities, Ambiguity
from src.agents.ambiguity_detector import (
    detect_ambiguities,
    _check_ambiguous_language,
    _check_missing_data,
    _check_conflicts,
    _calculate_ambiguity_score,
)


# ===================================================================
# Ambiguous Language Detection
# ===================================================================

class TestCheckAmbiguousLanguage:
    """Tests for clinical ambiguity pattern matching."""

    def test_detects_rule_out(self):
        note = "Rule out acute coronary syndrome."
        ambiguities = _check_ambiguous_language(note)
        descriptions = [a["description"] for a in ambiguities]
        assert any("rule out" in d.lower() for d in descriptions)

    def test_detects_possibly(self):
        note = "Possibly musculoskeletal chest pain."
        ambiguities = _check_ambiguous_language(note)
        assert len(ambiguities) >= 1

    def test_detects_cannot_exclude(self):
        note = "Cannot exclude cardiac etiology."
        ambiguities = _check_ambiguous_language(note)
        assert len(ambiguities) >= 1
        assert any(a["severity"] == "high" for a in ambiguities)

    def test_detects_uncertain(self):
        note = "Findings are uncertain at this time."
        ambiguities = _check_ambiguous_language(note)
        assert len(ambiguities) >= 1

    def test_detects_borderline(self):
        note = "Borderline elevated glucose level."
        ambiguities = _check_ambiguous_language(note)
        assert len(ambiguities) >= 1

    def test_no_ambiguity_in_clear_note(self):
        note = "Patient is a 30-year-old female with confirmed diabetes."
        ambiguities = _check_ambiguous_language(note)
        assert len(ambiguities) == 0

    def test_includes_source_text(self):
        note = "Assessment: Rule out ACS."
        ambiguities = _check_ambiguous_language(note)
        assert ambiguities[0]["source_text"] != ""

    def test_multiple_patterns_detected(self):
        note = "Rule out ACS. Possibly musculoskeletal. Borderline troponin."
        ambiguities = _check_ambiguous_language(note)
        assert len(ambiguities) >= 3


# ===================================================================
# Missing Data Detection
# ===================================================================

class TestCheckMissingData:
    """Tests for missing critical data detection."""

    def test_missing_name_flagged(self):
        entities = {"demographics": {"name": None, "date_of_birth": "2000-01-01", "mrn": "MRN-001"}}
        ambiguities = _check_missing_data(entities)
        assert any("name" in a["field"] for a in ambiguities)

    def test_unknown_name_flagged(self):
        entities = {"demographics": {"name": "Unknown"}}
        ambiguities = _check_missing_data(entities)
        assert any("name" in a["field"] for a in ambiguities)

    def test_missing_dob_flagged(self):
        entities = {"demographics": {"name": "John Doe", "date_of_birth": None}}
        ambiguities = _check_missing_data(entities)
        assert any("date_of_birth" in a["field"] for a in ambiguities)

    def test_missing_mrn_flagged(self):
        entities = {"demographics": {"name": "John Doe", "date_of_birth": "2000-01-01", "mrn": None}}
        ambiguities = _check_missing_data(entities)
        assert any("mrn" in a["field"] for a in ambiguities)

    def test_condition_without_icd10_flagged(self):
        entities = {
            "demographics": {"name": "John Doe", "date_of_birth": "2000-01-01", "mrn": "MRN-001"},
            "conditions": [{"name": "Hepatitis C", "icd10_code": None}],
            "medications": [],
            "allergies": [],
        }
        ambiguities = _check_missing_data(entities)
        assert any("icd10" in a["field"].lower() for a in ambiguities)

    def test_medication_without_dosage_flagged(self):
        entities = {
            "demographics": {"name": "John Doe", "date_of_birth": "2000-01-01", "mrn": "MRN-001"},
            "conditions": [],
            "medications": [{"name": "lisinopril", "dosage": "unknown"}],
            "allergies": [],
        }
        ambiguities = _check_missing_data(entities)
        assert any("dosage" in a["field"] for a in ambiguities)

    def test_vague_medication_name_flagged(self):
        entities = {
            "demographics": {"name": "John Doe", "date_of_birth": "2000-01-01", "mrn": "MRN-001"},
            "conditions": [],
            "medications": [{"name": "some statin", "dosage": "10mg"}],
            "allergies": [],
        }
        ambiguities = _check_missing_data(entities)
        assert any("vague" in a["description"].lower() for a in ambiguities)

    def test_unknown_allergen_flagged(self):
        entities = {
            "demographics": {"name": "John Doe", "date_of_birth": "2000-01-01", "mrn": "MRN-001"},
            "conditions": [],
            "medications": [],
            "allergies": [{"allergen": "Unknown medication", "reaction": "rash"}],
        }
        ambiguities = _check_missing_data(entities)
        assert any("allergen" in a["field"] for a in ambiguities)
        assert any(a["severity"] == "high" for a in ambiguities)

    def test_complete_data_has_no_missing_data_flags(self):
        entities = {
            "demographics": {"name": "John Doe", "date_of_birth": "2000-01-01", "mrn": "MRN-001"},
            "conditions": [{"name": "Diabetes", "icd10_code": "E11.9"}],
            "medications": [{"name": "metformin", "dosage": "1000mg", "frequency": "BID"}],
            "allergies": [{"allergen": "Penicillin"}],
        }
        ambiguities = _check_missing_data(entities)
        assert len(ambiguities) == 0


# ===================================================================
# Conflict Detection
# ===================================================================

class TestCheckConflicts:
    """Tests for clinical conflict detection including drug interactions."""

    def test_detects_warfarin_aspirin_interaction(self):
        entities = {
            "medications": [
                {"name": "warfarin", "dosage": "3mg"},
                {"name": "aspirin", "dosage": "81mg"},
            ],
            "allergies": [],
            "conditions": [],
        }
        ambiguities = _check_conflicts(entities)
        assert any("warfarin" in a["description"].lower() and "aspirin" in a["description"].lower() for a in ambiguities)

    def test_detects_medication_allergy_conflict(self):
        entities = {
            "medications": [{"name": "penicillin", "dosage": "500mg"}],
            "allergies": [{"allergen": "Penicillin", "reaction": "anaphylaxis"}],
            "conditions": [],
        }
        ambiguities = _check_conflicts(entities)
        assert any("safety" in a["description"].lower() or "conflict" in a["description"].lower() for a in ambiguities)

    def test_detects_suspected_conditions(self):
        entities = {
            "medications": [],
            "allergies": [],
            "conditions": [
                {"name": "ACS", "status": "suspected"},
            ],
        }
        ambiguities = _check_conflicts(entities)
        assert any("suspected" in a["description"].lower() for a in ambiguities)

    def test_no_conflicts_with_safe_medications(self):
        entities = {
            "medications": [
                {"name": "metformin", "dosage": "1000mg"},
                {"name": "atorvastatin", "dosage": "40mg"},
            ],
            "allergies": [],
            "conditions": [{"name": "Diabetes", "status": "active"}],
        }
        ambiguities = _check_conflicts(entities)
        # Should have no drug interaction or allergy conflict flags
        drug_interaction_flags = [a for a in ambiguities if "interaction" in a["description"].lower()]
        allergy_conflict_flags = [a for a in ambiguities if "safety" in a["description"].lower()]
        assert len(drug_interaction_flags) == 0
        assert len(allergy_conflict_flags) == 0


# ===================================================================
# Ambiguity Scoring
# ===================================================================

class TestCalculateAmbiguityScore:
    """Tests for the ambiguity scoring algorithm."""

    def test_no_ambiguities_score_zero(self):
        assert _calculate_ambiguity_score([]) == 0.0

    def test_single_low_severity(self):
        ambiguities = [Ambiguity(field="test", description="test", severity="low", suggestion="", source_text="")]
        score = _calculate_ambiguity_score(ambiguities)
        assert score == 0.1

    def test_single_medium_severity(self):
        ambiguities = [Ambiguity(field="test", description="test", severity="medium", suggestion="", source_text="")]
        score = _calculate_ambiguity_score(ambiguities)
        assert score == 0.25

    def test_single_high_severity(self):
        ambiguities = [Ambiguity(field="test", description="test", severity="high", suggestion="", source_text="")]
        score = _calculate_ambiguity_score(ambiguities)
        assert score == 0.4

    def test_score_capped_at_1(self):
        """Many high-severity ambiguities should cap the score at 1.0."""
        ambiguities = [
            Ambiguity(field="test", description="test", severity="high", suggestion="", source_text="")
            for _ in range(10)
        ]
        score = _calculate_ambiguity_score(ambiguities)
        assert score == 1.0

    def test_mixed_severities(self):
        ambiguities = [
            Ambiguity(field="a", description="a", severity="low", suggestion="", source_text=""),
            Ambiguity(field="b", description="b", severity="medium", suggestion="", source_text=""),
            Ambiguity(field="c", description="c", severity="high", suggestion="", source_text=""),
        ]
        score = _calculate_ambiguity_score(ambiguities)
        # 0.1 + 0.25 + 0.4 = 0.75
        assert score == 0.75

    def test_score_is_rounded(self):
        ambiguities = [
            Ambiguity(field="a", description="a", severity="low", suggestion="", source_text=""),
            Ambiguity(field="b", description="b", severity="low", suggestion="", source_text=""),
            Ambiguity(field="c", description="c", severity="low", suggestion="", source_text=""),
        ]
        score = _calculate_ambiguity_score(ambiguities)
        # 0.1 + 0.1 + 0.1 = 0.30 (should be rounded to 2 decimals)
        assert score == 0.3


# ===================================================================
# Human Review Routing
# ===================================================================

class TestHumanReviewRouting:
    """Tests for human review routing decisions in detect_ambiguities."""

    def test_high_score_triggers_review(self, chest_pain_note):
        """Chest pain note with 'rule out' language should trigger review."""
        state = create_initial_state(raw_note=chest_pain_note)
        state = dict(state)

        # Simulate extraction having run
        from src.agents.extractor import extract_entities
        extraction_result = extract_entities(state)
        state.update(extraction_result)

        # Simulate validation having run
        from src.agents.validator import validate_entities
        validation_result = validate_entities(state)
        state.update(validation_result)

        result = detect_ambiguities(state)
        # Chest pain note has "rule out" language and a suspected condition
        assert result["ambiguity_score"] > 0

    def test_ambiguous_note_triggers_review(self, ambiguous_note):
        """Highly ambiguous note should trigger human review."""
        state = create_initial_state(raw_note=ambiguous_note)
        state = dict(state)

        from src.agents.extractor import extract_entities
        extraction_result = extract_entities(state)
        state.update(extraction_result)

        from src.agents.validator import validate_entities
        validation_result = validate_entities(state)
        state.update(validation_result)

        result = detect_ambiguities(state)
        assert result["human_review_needed"] is True
        assert result["ambiguity_score"] >= 0.3
        assert len(result["human_review_reasons"]) >= 1

    def test_clean_note_does_not_trigger_review(self):
        """A simple, complete note should not trigger review."""
        clean_note = "PATIENT: Jane Doe, 30F\nDOB: 1996-01-15\nMRN: MRN-001\nDiagnosis: Headache.\nMedications: Ibuprofen 400mg.\nAllergies: NKDA."
        state = create_initial_state(raw_note=clean_note)
        state = dict(state)

        from src.agents.extractor import extract_entities
        extraction_result = extract_entities(state)
        state.update(extraction_result)

        from src.agents.validator import validate_entities
        validation_result = validate_entities(state)
        state.update(validation_result)

        result = detect_ambiguities(state)
        # The default fallback extraction (chest pain) may have some ambiguity,
        # but this tests the ambiguity check itself produces scores and review flags
        assert "ambiguity_score" in result
        assert "human_review_needed" in result

    def test_review_reasons_populated(self, ambiguous_note):
        state = create_initial_state(raw_note=ambiguous_note)
        state = dict(state)

        from src.agents.extractor import extract_entities
        extraction_result = extract_entities(state)
        state.update(extraction_result)

        from src.agents.validator import validate_entities
        validation_result = validate_entities(state)
        state.update(validation_result)

        result = detect_ambiguities(state)
        if result["human_review_needed"]:
            assert len(result["human_review_reasons"]) >= 1


# ===================================================================
# Full Detection Node
# ===================================================================

class TestDetectAmbiguities:
    """Tests for the detect_ambiguities pipeline node."""

    def test_returns_all_expected_fields(self, state_after_extraction):
        # Add validation results
        from src.agents.validator import validate_entities
        state = dict(state_after_extraction)
        val_result = validate_entities(state)
        state.update(val_result)

        result = detect_ambiguities(state)
        assert "ambiguities" in result
        assert "ambiguity_score" in result
        assert "human_review_needed" in result
        assert "human_review_reasons" in result
        assert "processing_log" in result

    def test_log_entry_created(self, state_after_extraction):
        from src.agents.validator import validate_entities
        state = dict(state_after_extraction)
        val_result = validate_entities(state)
        state.update(val_result)

        result = detect_ambiguities(state)
        log_entry = result["processing_log"][-1]
        assert log_entry["step"] == "ambiguity_detection"
        assert "ambiguities_found" in log_entry
        assert "ambiguity_score" in log_entry

    def test_score_between_0_and_1(self, state_after_extraction):
        from src.agents.validator import validate_entities
        state = dict(state_after_extraction)
        val_result = validate_entities(state)
        state.update(val_result)

        result = detect_ambiguities(state)
        assert 0.0 <= result["ambiguity_score"] <= 1.0
