"""
Structured Logging for Clinical Audit Trail.

Provides a configured logger for the clinical intake pipeline that emits
structured JSON log records suitable for clinical audit trails. Each log
entry includes a timestamp, pipeline step, severity, and structured data
fields relevant to the event.

In a production deployment, these logs would be shipped to a centralized
log aggregation system (e.g., ELK stack, Splunk) and retained per
regulatory requirements (HIPAA minimum 6 years, some states require longer).

Usage:
    from src.audit_logger import get_audit_logger

    logger = get_audit_logger()
    logger.info("extraction_complete", extra={
        "clinical_event": {
            "note_id": "note-001",
            "step": "extract",
            "conditions_extracted": 5,
        }
    })
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class ClinicalAuditFormatter(logging.Formatter):
    """
    JSON formatter for clinical audit log records.

    Produces structured JSON lines with the following fields:
    - timestamp: ISO-8601 UTC timestamp
    - level: log level (INFO, WARNING, ERROR, CRITICAL)
    - logger: logger name
    - message: human-readable message
    - clinical_event: structured data dict (if provided via extra)
    - pipeline_step: the current pipeline step (if provided)
    - note_id: the clinical note identifier (if provided)
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Include structured clinical event data if provided
        clinical_event = getattr(record, "clinical_event", None)
        if clinical_event and isinstance(clinical_event, dict):
            log_entry["clinical_event"] = clinical_event

            # Promote key fields to top level for easier querying
            if "note_id" in clinical_event:
                log_entry["note_id"] = clinical_event["note_id"]
            if "step" in clinical_event:
                log_entry["pipeline_step"] = clinical_event["step"]

        return json.dumps(log_entry, default=str)


def get_audit_logger(
    name: str = "clinical_intake_pipeline",
    level: int = logging.INFO,
    stream: Any = None,
) -> logging.Logger:
    """
    Get or create the clinical audit trail logger.

    Returns a logger configured with the ClinicalAuditFormatter.
    The logger is created once and cached; subsequent calls return
    the same logger instance.

    Args:
        name: Logger name. Defaults to 'clinical_intake_pipeline'.
        level: Minimum log level. Defaults to INFO.
        stream: Output stream. Defaults to sys.stderr.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    if not logger.handlers:
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(ClinicalAuditFormatter())
        logger.addHandler(handler)
        logger.setLevel(level)

    return logger


def log_pipeline_event(
    logger: logging.Logger,
    step: str,
    note_id: str,
    *,
    level: int = logging.INFO,
    message: str = "",
    **kwargs: Any,
) -> None:
    """
    Convenience function to log a pipeline event with structured data.

    Args:
        logger: The audit logger instance.
        step: Pipeline step name (e.g., 'extract', 'validate').
        note_id: The clinical note identifier.
        level: Log level (default INFO).
        message: Human-readable message.
        **kwargs: Additional structured data fields to include.
    """
    event_data: dict[str, Any] = {
        "step": step,
        "note_id": note_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    event_data.update(kwargs)

    logger.log(
        level,
        message or f"Pipeline step: {step}",
        extra={"clinical_event": event_data},
    )


def log_extraction_event(
    logger: logging.Logger,
    note_id: str,
    conditions_count: int,
    medications_count: int,
    allergies_count: int,
    risk_factors_count: int,
) -> None:
    """Log the completion of entity extraction."""
    log_pipeline_event(
        logger,
        step="extraction",
        note_id=note_id,
        message="Entity extraction completed",
        conditions_extracted=conditions_count,
        medications_extracted=medications_count,
        allergies_extracted=allergies_count,
        risk_factors_identified=risk_factors_count,
    )


def log_validation_event(
    logger: logging.Logger,
    note_id: str,
    resources_created: int,
    resources_valid: int,
    all_valid: bool,
    errors: list[dict[str, Any]] | None = None,
) -> None:
    """Log the completion of FHIR validation."""
    level = logging.INFO if all_valid else logging.WARNING
    log_pipeline_event(
        logger,
        step="validation",
        note_id=note_id,
        level=level,
        message=f"FHIR validation {'passed' if all_valid else 'failed'}",
        resources_created=resources_created,
        resources_valid=resources_valid,
        all_valid=all_valid,
        validation_errors=errors or [],
    )


def log_ambiguity_event(
    logger: logging.Logger,
    note_id: str,
    ambiguity_score: float,
    ambiguities_found: int,
    high_severity_count: int,
    human_review_needed: bool,
) -> None:
    """Log the completion of ambiguity detection."""
    level = logging.WARNING if human_review_needed else logging.INFO
    log_pipeline_event(
        logger,
        step="ambiguity_detection",
        note_id=note_id,
        level=level,
        message=f"Ambiguity detection completed (score={ambiguity_score})",
        ambiguity_score=ambiguity_score,
        ambiguities_found=ambiguities_found,
        high_severity_count=high_severity_count,
        human_review_needed=human_review_needed,
    )


def log_human_review_event(
    logger: logging.Logger,
    note_id: str,
    decision: str,
    reviewer: str,
    ambiguities_reviewed: int,
) -> None:
    """Log a human review decision."""
    log_pipeline_event(
        logger,
        step="human_review",
        note_id=note_id,
        message=f"Human review decision: {decision}",
        decision=decision,
        reviewer=reviewer,
        ambiguities_reviewed=ambiguities_reviewed,
    )


def log_bundle_event(
    logger: logging.Logger,
    note_id: str,
    bundle_id: str,
    entries_count: int,
    resource_counts: dict[str, int],
    final_status: str,
) -> None:
    """Log the completion of bundle assembly."""
    log_pipeline_event(
        logger,
        step="bundle_writer",
        note_id=note_id,
        message=f"FHIR Bundle assembled ({entries_count} entries)",
        bundle_id=bundle_id,
        entries_count=entries_count,
        resource_counts=resource_counts,
        final_status=final_status,
    )


def log_error_event(
    logger: logging.Logger,
    note_id: str,
    step: str,
    error_message: str,
) -> None:
    """Log a pipeline error."""
    log_pipeline_event(
        logger,
        step=step,
        note_id=note_id,
        level=logging.ERROR,
        message=f"Pipeline error at {step}: {error_message}",
        error=error_message,
    )
