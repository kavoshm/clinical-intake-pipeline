"""
Unit tests for src/audit_logger.py -- structured clinical audit logging.
"""

from __future__ import annotations

import io
import json
import logging

import pytest

from src.audit_logger import (
    ClinicalAuditFormatter,
    get_audit_logger,
    log_pipeline_event,
    log_extraction_event,
    log_validation_event,
    log_ambiguity_event,
    log_human_review_event,
    log_bundle_event,
    log_error_event,
)


@pytest.fixture
def log_stream():
    """Provide a StringIO stream to capture log output."""
    return io.StringIO()


@pytest.fixture
def audit_logger(log_stream):
    """Create a fresh audit logger writing to a captured stream."""
    # Use a unique name per test to avoid handler accumulation
    import uuid
    name = f"test_audit_{uuid.uuid4().hex[:8]}"
    logger = get_audit_logger(name=name, stream=log_stream)
    return logger


def _parse_log_line(stream: io.StringIO) -> dict:
    """Parse the last JSON log line from the stream."""
    stream.seek(0)
    lines = stream.read().strip().split("\n")
    return json.loads(lines[-1])


class TestClinicalAuditFormatter:
    """Tests for the JSON log formatter."""

    def test_produces_valid_json(self, audit_logger, log_stream):
        audit_logger.info("test message")
        entry = _parse_log_line(log_stream)
        assert isinstance(entry, dict)

    def test_includes_timestamp(self, audit_logger, log_stream):
        audit_logger.info("test message")
        entry = _parse_log_line(log_stream)
        assert "timestamp" in entry

    def test_includes_level(self, audit_logger, log_stream):
        audit_logger.info("test message")
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "INFO"

    def test_includes_message(self, audit_logger, log_stream):
        audit_logger.info("test message")
        entry = _parse_log_line(log_stream)
        assert entry["message"] == "test message"

    def test_includes_clinical_event(self, audit_logger, log_stream):
        audit_logger.info("test", extra={"clinical_event": {"step": "extract", "note_id": "n001"}})
        entry = _parse_log_line(log_stream)
        assert "clinical_event" in entry
        assert entry["clinical_event"]["step"] == "extract"

    def test_promotes_note_id(self, audit_logger, log_stream):
        audit_logger.info("test", extra={"clinical_event": {"note_id": "n001"}})
        entry = _parse_log_line(log_stream)
        assert entry["note_id"] == "n001"

    def test_promotes_pipeline_step(self, audit_logger, log_stream):
        audit_logger.info("test", extra={"clinical_event": {"step": "validate"}})
        entry = _parse_log_line(log_stream)
        assert entry["pipeline_step"] == "validate"

    def test_warning_level(self, audit_logger, log_stream):
        audit_logger.warning("warn message")
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "WARNING"

    def test_error_level(self, audit_logger, log_stream):
        audit_logger.error("error message")
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "ERROR"


class TestLogPipelineEvent:
    """Tests for the convenience logging function."""

    def test_log_pipeline_event(self, audit_logger, log_stream):
        log_pipeline_event(audit_logger, step="extract", note_id="n001", message="Testing")
        entry = _parse_log_line(log_stream)
        assert entry["clinical_event"]["step"] == "extract"
        assert entry["clinical_event"]["note_id"] == "n001"

    def test_log_with_extra_kwargs(self, audit_logger, log_stream):
        log_pipeline_event(audit_logger, step="extract", note_id="n001", conditions_count=5)
        entry = _parse_log_line(log_stream)
        assert entry["clinical_event"]["conditions_count"] == 5


class TestSpecializedLogFunctions:
    """Tests for the domain-specific logging convenience functions."""

    def test_log_extraction_event(self, audit_logger, log_stream):
        log_extraction_event(audit_logger, note_id="n001",
                            conditions_count=5, medications_count=3,
                            allergies_count=1, risk_factors_count=4)
        entry = _parse_log_line(log_stream)
        assert entry["clinical_event"]["step"] == "extraction"
        assert entry["clinical_event"]["conditions_extracted"] == 5
        assert entry["clinical_event"]["medications_extracted"] == 3

    def test_log_validation_event_pass(self, audit_logger, log_stream):
        log_validation_event(audit_logger, note_id="n001",
                            resources_created=8, resources_valid=8, all_valid=True)
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "INFO"
        assert entry["clinical_event"]["all_valid"] is True

    def test_log_validation_event_fail(self, audit_logger, log_stream):
        log_validation_event(audit_logger, note_id="n001",
                            resources_created=8, resources_valid=6, all_valid=False,
                            errors=[{"resource": "Patient", "errors": ["Missing name"]}])
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "WARNING"
        assert entry["clinical_event"]["all_valid"] is False

    def test_log_ambiguity_event_no_review(self, audit_logger, log_stream):
        log_ambiguity_event(audit_logger, note_id="n001",
                           ambiguity_score=0.15, ambiguities_found=2,
                           high_severity_count=0, human_review_needed=False)
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "INFO"
        assert entry["clinical_event"]["human_review_needed"] is False

    def test_log_ambiguity_event_with_review(self, audit_logger, log_stream):
        log_ambiguity_event(audit_logger, note_id="n001",
                           ambiguity_score=0.55, ambiguities_found=6,
                           high_severity_count=3, human_review_needed=True)
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "WARNING"
        assert entry["clinical_event"]["human_review_needed"] is True

    def test_log_human_review_event(self, audit_logger, log_stream):
        log_human_review_event(audit_logger, note_id="n001",
                              decision="approved_with_notes",
                              reviewer="Dr. Smith",
                              ambiguities_reviewed=3)
        entry = _parse_log_line(log_stream)
        assert entry["clinical_event"]["decision"] == "approved_with_notes"
        assert entry["clinical_event"]["reviewer"] == "Dr. Smith"

    def test_log_bundle_event(self, audit_logger, log_stream):
        log_bundle_event(audit_logger, note_id="n001",
                        bundle_id="bundle-abc123",
                        entries_count=12,
                        resource_counts={"Patient": 1, "Condition": 5},
                        final_status="completed")
        entry = _parse_log_line(log_stream)
        assert entry["clinical_event"]["bundle_id"] == "bundle-abc123"
        assert entry["clinical_event"]["entries_count"] == 12

    def test_log_error_event(self, audit_logger, log_stream):
        log_error_event(audit_logger, note_id="n001",
                       step="validate", error_message="Schema validation failed")
        entry = _parse_log_line(log_stream)
        assert entry["level"] == "ERROR"
        assert entry["clinical_event"]["error"] == "Schema validation failed"


class TestGetAuditLogger:
    """Tests for logger factory function."""

    def test_returns_logger(self):
        logger = get_audit_logger(name="test_factory")
        assert isinstance(logger, logging.Logger)

    def test_same_logger_returned(self):
        logger1 = get_audit_logger(name="test_same")
        logger2 = get_audit_logger(name="test_same")
        assert logger1 is logger2

    def test_no_duplicate_handlers(self):
        name = "test_no_dup"
        get_audit_logger(name=name)
        get_audit_logger(name=name)
        logger = logging.getLogger(name)
        assert len(logger.handlers) == 1
