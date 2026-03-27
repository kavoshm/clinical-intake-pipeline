"""
LangGraph State Definition for the Clinical Intake Pipeline.

Defines the IntakeState TypedDict that flows through the pipeline graph.
Each node reads from this state and returns a partial update. Fields use
sensible defaults so the pipeline can start with just a raw_note.

In a production LangGraph setup, list fields that should accumulate
(like processing_log) would use Annotated[list, operator.add].
"""

from __future__ import annotations

from typing import Any, TypedDict


class ExtractedEntities(TypedDict, total=False):
    """Structured entities extracted from a clinical note."""

    demographics: dict[str, Any]
    conditions: list[dict[str, Any]]
    medications: list[dict[str, Any]]
    allergies: list[dict[str, Any]]
    risk_factors: list[str]
    vitals: dict[str, Any]
    chief_complaint: str


class FHIRResource(TypedDict, total=False):
    """A validated FHIR resource with metadata."""

    resource_type: str
    resource: dict[str, Any]
    valid: bool
    errors: list[str]
    warnings: list[str]


class Ambiguity(TypedDict, total=False):
    """A detected ambiguity in the clinical data."""

    field: str
    description: str
    severity: str  # "low", "medium", "high"
    suggestion: str
    source_text: str


class IntakeState(TypedDict, total=False):
    """
    Complete state for the clinical intake pipeline.

    This TypedDict defines every field that flows through the LangGraph
    state graph. Each node reads the full state and returns a partial
    update containing only the fields it modifies.

    In LangGraph:
        from langgraph.graph import StateGraph
        graph = StateGraph(IntakeState)
    """

    # -- Input --
    raw_note: str
    note_id: str
    source_file: str

    # -- Extraction --
    extracted_entities: ExtractedEntities

    # -- FHIR Mapping & Validation --
    fhir_resources: list[FHIRResource]
    validation_errors: list[dict[str, Any]]
    validation_passed: bool

    # -- Ambiguity Detection --
    ambiguities: list[Ambiguity]
    ambiguity_score: float  # 0.0 (clear) to 1.0 (highly ambiguous)

    # -- Human Review --
    human_review_needed: bool
    human_review_reasons: list[str]
    human_decision: dict[str, Any]

    # -- Output --
    final_bundle: dict[str, Any]

    # -- Control --
    current_step: str
    retry_count: int
    status: str  # "new", "processing", "awaiting_review", "completed", "error"
    processing_log: list[dict[str, Any]]
    error: str | None


def create_initial_state(
    raw_note: str,
    note_id: str = "",
    source_file: str = "",
) -> IntakeState:
    """
    Create an initial IntakeState with sensible defaults.

    Args:
        raw_note: The raw clinical note text.
        note_id: Optional identifier for the note.
        source_file: Optional source file path.

    Returns:
        A fully initialized IntakeState ready for pipeline processing.
    """
    return IntakeState(
        raw_note=raw_note,
        note_id=note_id or "note-001",
        source_file=source_file,
        extracted_entities=ExtractedEntities(
            demographics={},
            conditions=[],
            medications=[],
            allergies=[],
            risk_factors=[],
            vitals={},
            chief_complaint="",
        ),
        fhir_resources=[],
        validation_errors=[],
        validation_passed=False,
        ambiguities=[],
        ambiguity_score=0.0,
        human_review_needed=False,
        human_review_reasons=[],
        human_decision={},
        final_bundle={},
        current_step="start",
        retry_count=0,
        status="new",
        processing_log=[],
        error=None,
    )
