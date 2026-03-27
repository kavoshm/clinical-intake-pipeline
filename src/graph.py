"""
Main LangGraph Pipeline for the Clinical Intake System.

Defines the state graph with nodes, edges, and conditional routing.
The pipeline processes a raw clinical note through:
  extract -> validate -> check_ambiguity -> (human_review | auto_approve) -> write_bundle

Supports retry logic for validation failures and streaming of
intermediate results.

In production, this would use:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver

For offline/demo use, this module provides a simulated graph runner
that follows the same execution pattern.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Callable

from .state import IntakeState, create_initial_state
from .agents.extractor import extract_entities
from .agents.validator import validate_entities
from .agents.ambiguity_detector import detect_ambiguities
from .agents.bundle_writer import write_bundle


# ===================================================================
# Conditional Edge Functions
# ===================================================================

def should_retry_validation(state: IntakeState) -> str:
    """
    Determine whether to retry validation or proceed.

    Returns:
        "retry" if validation failed and retries remain,
        "check_ambiguity" if validation passed or max retries reached.
    """
    MAX_RETRIES = 2
    passed = state.get("validation_passed", False)
    retry_count = state.get("retry_count", 0)

    if passed:
        return "check_ambiguity"
    elif retry_count < MAX_RETRIES:
        return "retry"
    else:
        # Proceed with warnings after max retries
        return "check_ambiguity"


def route_after_ambiguity(state: IntakeState) -> str:
    """
    Route based on ambiguity detection results.

    Returns:
        "human_review" if human review is needed,
        "write_bundle" if the data is clear enough to proceed.
    """
    if state.get("human_review_needed", False):
        return "human_review"
    return "write_bundle"


# ===================================================================
# Additional Nodes
# ===================================================================

def retry_extraction(state: IntakeState) -> dict[str, Any]:
    """
    Retry extraction with modified approach after validation failure.

    In production, this would re-run the LLM with a modified prompt
    that specifically targets the validation errors.
    """
    retry_count = state.get("retry_count", 0) + 1

    log_entry = {
        "step": "retry_extraction",
        "timestamp": datetime.now().isoformat(),
        "retry_count": retry_count,
        "previous_errors": [
            e.get("errors", [])
            for e in state.get("validation_errors", [])
        ],
    }

    return {
        "retry_count": retry_count,
        "current_step": "retry_extraction",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }


def human_review_node(state: IntakeState) -> dict[str, Any]:
    """
    Human review node -- in production, the graph would INTERRUPT here.

    In LangGraph:
        app = graph.compile(
            checkpointer=MemorySaver(),
            interrupt_before=["human_review"],
        )

    For demo purposes, this simulates a human reviewer approving
    the data with minor modifications.
    """
    ambiguities = state.get("ambiguities", [])
    review_reasons = state.get("human_review_reasons", [])

    # Simulate human decision
    human_decision: dict[str, Any] = {
        "reviewer": "Dr. Clinical Reviewer",
        "timestamp": datetime.now().isoformat(),
        "decision": "approved_with_notes",
        "notes": (
            f"Reviewed {len(ambiguities)} ambiguities. "
            "High-severity items addressed. Proceeding with bundle creation."
        ),
        "resolved_ambiguities": [
            a.get("description", "")
            for a in ambiguities
            if a.get("severity") == "high"
        ],
        "review_reasons_addressed": review_reasons,
    }

    log_entry = {
        "step": "human_review",
        "timestamp": datetime.now().isoformat(),
        "decision": human_decision["decision"],
        "ambiguities_reviewed": len(ambiguities),
        "reviewer": human_decision["reviewer"],
    }

    return {
        "human_decision": human_decision,
        "current_step": "human_review",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }


def auto_approve_node(state: IntakeState) -> dict[str, Any]:
    """Auto-approve node for cases that don't need human review."""
    log_entry = {
        "step": "auto_approve",
        "timestamp": datetime.now().isoformat(),
        "ambiguity_score": state.get("ambiguity_score", 0.0),
    }

    return {
        "human_decision": {
            "decision": "auto_approved",
            "timestamp": datetime.now().isoformat(),
        },
        "current_step": "auto_approve",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }


# ===================================================================
# Graph Definition (simulated LangGraph)
# ===================================================================

class ClinicalIntakeGraph:
    """
    The main pipeline graph for clinical intake processing.

    In production with LangGraph:

        from langgraph.graph import StateGraph, END
        from langgraph.checkpoint.memory import MemorySaver

        graph = StateGraph(IntakeState)

        # Add nodes
        graph.add_node("extract", extract_entities)
        graph.add_node("validate", validate_entities)
        graph.add_node("retry_extraction", retry_extraction)
        graph.add_node("check_ambiguity", detect_ambiguities)
        graph.add_node("human_review", human_review_node)
        graph.add_node("auto_approve", auto_approve_node)
        graph.add_node("write_bundle", write_bundle)

        # Set entry point
        graph.set_entry_point("extract")

        # Add edges
        graph.add_edge("extract", "validate")
        graph.add_conditional_edges("validate", should_retry_validation, {
            "retry": "retry_extraction",
            "check_ambiguity": "check_ambiguity",
        })
        graph.add_edge("retry_extraction", "extract")
        graph.add_conditional_edges("check_ambiguity", route_after_ambiguity, {
            "human_review": "human_review",
            "write_bundle": "auto_approve",
        })
        graph.add_edge("human_review", "write_bundle")
        graph.add_edge("auto_approve", "write_bundle")
        graph.add_edge("write_bundle", END)

        # Compile with checkpointing and interrupt support
        app = graph.compile(
            checkpointer=MemorySaver(),
            interrupt_before=["human_review"],
        )
    """

    def __init__(self) -> None:
        self.nodes: dict[str, Callable[..., dict[str, Any]]] = {
            "extract": extract_entities,
            "validate": validate_entities,
            "retry_extraction": retry_extraction,
            "check_ambiguity": detect_ambiguities,
            "human_review": human_review_node,
            "auto_approve": auto_approve_node,
            "write_bundle": write_bundle,
        }

    def invoke(
        self,
        state: IntakeState,
        *,
        verbose: bool = False,
    ) -> IntakeState:
        """
        Execute the full pipeline.

        Args:
            state: Initial pipeline state.
            verbose: If True, print each step as it executes.

        Returns:
            Final pipeline state with the completed Bundle.
        """
        current: dict[str, Any] = dict(state)

        def _run_node(name: str) -> None:
            nonlocal current
            if verbose:
                print(f"  [{name}]", end="", flush=True)
            node_func = self.nodes[name]
            update = node_func(current)  # type: ignore[arg-type]
            current.update(update)
            if verbose:
                print(" done")

        # Step 1: Extract
        _run_node("extract")

        # Step 2: Validate (with retry loop)
        MAX_RETRIES = 2
        for attempt in range(MAX_RETRIES + 1):
            _run_node("validate")

            route = should_retry_validation(current)  # type: ignore[arg-type]
            if route == "check_ambiguity":
                break
            elif route == "retry":
                _run_node("retry_extraction")
                _run_node("extract")

        # Step 3: Check ambiguity
        _run_node("check_ambiguity")

        # Step 4: Route to human review or auto-approve
        route = route_after_ambiguity(current)  # type: ignore[arg-type]
        if route == "human_review":
            _run_node("human_review")
        else:
            _run_node("auto_approve")

        # Step 5: Write bundle
        _run_node("write_bundle")

        return current  # type: ignore[return-value]

    def stream(
        self,
        state: IntakeState,
    ) -> list[tuple[str, dict[str, Any]]]:
        """
        Execute the pipeline and yield intermediate results.

        Returns a list of (node_name, state_update) tuples showing
        what each node produced.
        """
        current: dict[str, Any] = dict(state)
        events: list[tuple[str, dict[str, Any]]] = []

        def _run_and_record(name: str) -> None:
            nonlocal current
            node_func = self.nodes[name]
            update = node_func(current)  # type: ignore[arg-type]
            current.update(update)
            events.append((name, update))

        # Execute pipeline steps
        _run_and_record("extract")

        MAX_RETRIES = 2
        for _ in range(MAX_RETRIES + 1):
            _run_and_record("validate")
            route = should_retry_validation(current)  # type: ignore[arg-type]
            if route == "check_ambiguity":
                break
            elif route == "retry":
                _run_and_record("retry_extraction")
                _run_and_record("extract")

        _run_and_record("check_ambiguity")

        route = route_after_ambiguity(current)  # type: ignore[arg-type]
        if route == "human_review":
            _run_and_record("human_review")
        else:
            _run_and_record("auto_approve")

        _run_and_record("write_bundle")

        return events


def build_graph() -> ClinicalIntakeGraph:
    """Build and return the clinical intake pipeline graph."""
    return ClinicalIntakeGraph()
