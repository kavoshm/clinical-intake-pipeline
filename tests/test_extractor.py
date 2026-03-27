"""
Unit tests for src/agents/extractor.py -- entity extraction agent.
"""

from __future__ import annotations

import pytest

from src.state import create_initial_state
from src.agents.extractor import extract_entities, _identify_note_type, SIMULATED_EXTRACTIONS


class TestIdentifyNoteType:
    """Tests for note type identification logic."""

    def test_chest_pain_note(self, chest_pain_note):
        assert _identify_note_type(chest_pain_note) == "chest pain"

    def test_ambiguous_note(self, ambiguous_note):
        assert _identify_note_type(ambiguous_note) == "ambiguous"

    def test_depression_note(self):
        note = "PSYCHIATRIC INTAKE: Patient reports worsening depressive symptoms and difficulty sleeping."
        assert _identify_note_type(note) == "depression"

    def test_pediatric_note(self):
        note = "PEDIATRIC CLINIC: 3-year-old male with fever and new rash."
        assert _identify_note_type(note) == "pediatric"

    def test_geriatric_note(self):
        note = "GERIATRIC ASSESSMENT: elderly Dorothy with increasing confusion and polypharmacy."
        assert _identify_note_type(note) == "geriatric"

    def test_trauma_note(self):
        note = "TRAUMA ASSESSMENT: Patient fell from bicycle, right wrist fracture suspected."
        assert _identify_note_type(note) == "trauma"

    def test_pregnancy_note(self):
        note = "PRENATAL VISIT: 28 weeks gestational hypertension noted."
        assert _identify_note_type(note) == "pregnancy"

    def test_substance_note(self):
        note = "INTAKE: Patient seeking treatment for opioid use disorder."
        assert _identify_note_type(note) == "substance"

    def test_unknown_defaults_to_chest_pain(self):
        note = "This is a completely unrecognizable note with no keywords."
        assert _identify_note_type(note) == "chest pain"

    def test_all_simulated_note_types_exist(self):
        expected_types = {"chest pain", "depression", "pediatric", "geriatric",
                         "trauma", "pregnancy", "substance", "ambiguous"}
        assert set(SIMULATED_EXTRACTIONS.keys()) == expected_types


class TestExtractEntities:
    """Tests for the extract_entities pipeline node."""

    def test_returns_extracted_entities(self, initial_state):
        result = extract_entities(initial_state)
        assert "extracted_entities" in result
        entities = result["extracted_entities"]
        assert "demographics" in entities
        assert "conditions" in entities
        assert "medications" in entities
        assert "allergies" in entities

    def test_returns_processing_log(self, initial_state):
        result = extract_entities(initial_state)
        assert "processing_log" in result
        log = result["processing_log"]
        assert len(log) >= 1
        assert log[-1]["step"] == "extract"

    def test_sets_status_to_processing(self, initial_state):
        result = extract_entities(initial_state)
        assert result["status"] == "processing"

    def test_sets_current_step(self, initial_state):
        result = extract_entities(initial_state)
        assert result["current_step"] == "extract"

    def test_chest_pain_extracts_correct_patient(self, initial_state):
        result = extract_entities(initial_state)
        demographics = result["extracted_entities"]["demographics"]
        assert demographics["name"] == "James Morrison"
        assert demographics["sex"] == "male"

    def test_chest_pain_extracts_conditions(self, initial_state):
        result = extract_entities(initial_state)
        conditions = result["extracted_entities"]["conditions"]
        assert len(conditions) >= 3
        condition_names = [c["name"].lower() for c in conditions]
        assert any("diabetes" in n for n in condition_names)
        assert any("hypertension" in n for n in condition_names)

    def test_chest_pain_extracts_medications(self, initial_state):
        result = extract_entities(initial_state)
        medications = result["extracted_entities"]["medications"]
        assert len(medications) >= 3
        med_names = [m["name"].lower() for m in medications]
        assert "metformin" in med_names
        assert "lisinopril" in med_names

    def test_chest_pain_extracts_allergies(self, initial_state):
        result = extract_entities(initial_state)
        allergies = result["extracted_entities"]["allergies"]
        assert len(allergies) >= 1
        assert allergies[0]["allergen"] == "Penicillin"

    def test_icd10_codes_populated(self, initial_state):
        result = extract_entities(initial_state)
        conditions = result["extracted_entities"]["conditions"]
        codes = [c.get("icd10_code") for c in conditions if c.get("icd10_code")]
        assert len(codes) >= 3  # Most conditions should have codes

    def test_ambiguous_note_extraction(self, ambiguous_note):
        state = create_initial_state(raw_note=ambiguous_note)
        result = extract_entities(state)
        demographics = result["extracted_entities"]["demographics"]
        assert demographics.get("date_of_birth") is None or demographics.get("name") == "Patient Name Unclear"

    def test_log_entry_has_timestamp(self, initial_state):
        result = extract_entities(initial_state)
        log = result["processing_log"][-1]
        assert "timestamp" in log

    def test_log_entry_has_counts(self, initial_state):
        result = extract_entities(initial_state)
        log = result["processing_log"][-1]
        assert "conditions_extracted" in log
        assert "medications_extracted" in log
        assert "allergies_extracted" in log
        assert log["conditions_extracted"] >= 1
