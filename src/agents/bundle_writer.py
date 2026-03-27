"""
FHIR Bundle Writer Agent.

Assembles validated FHIR resources into a complete FHIR R4 transaction
Bundle with proper entry structure, fullUrl references, and request
metadata.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from ..state import IntakeState, FHIRResource
from ..tools import generate_uuid, validate_fhir_resource


def _build_bundle_entry(
    resource: dict[str, Any],
    full_url: str | None = None,
) -> dict[str, Any]:
    """
    Build a Bundle entry for a single FHIR resource.

    Each entry includes:
    - fullUrl: a UUID URN for the resource
    - resource: the actual FHIR resource
    - request: HTTP method and URL for transaction processing
    """
    resource_type = resource.get("resourceType", "Unknown")
    resource_id = resource.get("id", uuid.uuid4().hex[:8])

    return {
        "fullUrl": full_url or generate_uuid(),
        "resource": resource,
        "request": {
            "method": "POST",
            "url": resource_type,
        },
    }


def write_bundle(state: IntakeState) -> dict[str, Any]:
    """
    Bundle writer node for the LangGraph pipeline.

    Takes validated FHIR resources from state and assembles them into
    a complete FHIR R4 transaction Bundle.

    The Bundle follows FHIR R4 conventions:
    - type: "transaction" (all entries are create operations)
    - Patient resource is always the first entry
    - All other resources reference the Patient via the fullUrl

    Args:
        state: Current pipeline state with fhir_resources.

    Returns:
        State update with final_bundle and status.
    """
    fhir_resources = state.get("fhir_resources", [])

    if not fhir_resources:
        log_entry = {
            "step": "bundle_writer",
            "timestamp": datetime.now().isoformat(),
            "error": "No FHIR resources to bundle",
        }
        return {
            "final_bundle": {},
            "status": "error",
            "error": "No FHIR resources available to create Bundle",
            "current_step": "bundle_writer",
            "processing_log": state.get("processing_log", []) + [log_entry],
        }

    # Separate Patient resource (must be first)
    patient_entries: list[FHIRResource] = []
    other_entries: list[FHIRResource] = []

    for fr in fhir_resources:
        if fr.get("resource_type") == "Patient":
            patient_entries.append(fr)
        else:
            other_entries.append(fr)

    # Build Bundle entries
    entries: list[dict[str, Any]] = []
    patient_full_url: str | None = None

    # Add Patient first
    for patient_fr in patient_entries:
        resource = patient_fr.get("resource", {})
        full_url = generate_uuid()
        patient_full_url = full_url
        entries.append(_build_bundle_entry(resource, full_url))

    # Add all other resources, updating patient references
    for fr in other_entries:
        resource = dict(fr.get("resource", {}))

        # Update patient references to use the Bundle-internal fullUrl
        if patient_full_url:
            if "subject" in resource:
                resource["subject"] = {"reference": patient_full_url}
            if "patient" in resource:
                resource["patient"] = {"reference": patient_full_url}

        entries.append(_build_bundle_entry(resource))

    # Assemble the Bundle
    bundle: dict[str, Any] = {
        "resourceType": "Bundle",
        "id": f"bundle-{uuid.uuid4().hex[:12]}",
        "type": "transaction",
        "timestamp": datetime.now().isoformat(),
        "entry": entries,
    }

    # Validate the Bundle itself
    bundle_validation = validate_fhir_resource("Bundle", bundle)

    # Count resources by type
    resource_counts: dict[str, int] = {}
    for entry in entries:
        rt = entry.get("resource", {}).get("resourceType", "Unknown")
        resource_counts[rt] = resource_counts.get(rt, 0) + 1

    # Log entry
    log_entry = {
        "step": "bundle_writer",
        "timestamp": datetime.now().isoformat(),
        "entries_count": len(entries),
        "resource_counts": resource_counts,
        "bundle_valid": bundle_validation["valid"],
        "bundle_id": bundle["id"],
    }

    # Determine final status
    has_errors = not bundle_validation["valid"]
    review_needed = state.get("human_review_needed", False)

    if has_errors:
        final_status = "completed_with_errors"
    elif review_needed:
        final_status = "completed_pending_review"
    else:
        final_status = "completed"

    return {
        "final_bundle": bundle,
        "status": final_status,
        "current_step": "bundle_writer",
        "processing_log": state.get("processing_log", []) + [log_entry],
    }
