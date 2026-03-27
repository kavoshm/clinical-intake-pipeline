"""
Entry point for the Agentic Clinical Intake Pipeline.

Demonstrates the full pipeline by processing a sample clinical note
and displaying the results including the FHIR Bundle, ambiguity report,
and processing trace.

Usage:
    python -m src.main
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .state import create_initial_state
from .graph import build_graph


# ===================================================================
# Sample Clinical Note (used when no file is provided)
# ===================================================================

SAMPLE_NOTE = """\
EMERGENCY DEPARTMENT INTAKE
Date: 2024-03-20
Provider: Dr. Elena Rodriguez, Emergency Medicine

PATIENT: James Morrison, 58M
MRN: MRN-2024-00501
DOB: 1966-05-14

CHIEF COMPLAINT:
Chest pain radiating to left arm, onset 2 hours ago.

HISTORY OF PRESENT ILLNESS:
58-year-old male with history of type 2 diabetes mellitus, hypertension, and
hyperlipidemia presenting with acute onset substernal chest pain radiating to
the left arm. Pain started while climbing stairs, described as pressure-like,
8/10 severity. Associated with diaphoresis and mild shortness of breath.
Patient took one sublingual nitroglycerin with partial relief.

Denies similar episodes in the past. No history of known coronary artery
disease. Father had MI at age 55.

PAST MEDICAL HISTORY:
1. Type 2 diabetes mellitus -- diagnosed 2015, on metformin
2. Essential hypertension -- on lisinopril
3. Hyperlipidemia -- on atorvastatin
4. Rule out acute coronary syndrome

CURRENT MEDICATIONS:
1. Metformin 1000mg PO BID
2. Lisinopril 20mg PO daily
3. Atorvastatin 40mg PO at bedtime
4. Aspirin 81mg PO daily
5. Nitroglycerin 0.4mg SL PRN (new -- given in field)

ALLERGIES:
- Penicillin: anaphylaxis (severe, life-threatening -- carries EpiPen)

VITAL SIGNS:
BP 168/95  HR 102  RR 22  SpO2 94% on RA  Temp 98.4F

ASSESSMENT:
1. Acute chest pain -- rule out ACS, ECG shows ST changes
2. Type 2 diabetes mellitus, stable
3. Essential hypertension, acutely elevated
4. Hyperlipidemia

PLAN:
- Serial troponins q3h
- Heparin drip if troponin positive
- Cardiology consult
- NPO for possible cath
"""


def run_demo() -> None:
    """Run the full pipeline demonstration."""
    print("=" * 70)
    print("AGENTIC CLINICAL INTAKE PIPELINE")
    print("LangGraph-based multi-agent clinical note processing")
    print("=" * 70)

    # Build the graph
    graph = build_graph()

    # Create initial state
    state = create_initial_state(
        raw_note=SAMPLE_NOTE,
        note_id="demo-chest-pain-001",
        source_file="<inline demo>",
    )

    # Run the pipeline
    print("\n--- Running Pipeline ---\n")
    print("Steps:")

    result = graph.invoke(state, verbose=True)

    # Display extracted entities
    entities = result.get("extracted_entities", {})
    demographics = entities.get("demographics", {})

    print(f"\n{'=' * 70}")
    print("EXTRACTED ENTITIES")
    print("=" * 70)
    print(f"  Patient: {demographics.get('name', 'Unknown')}")
    print(f"  DOB: {demographics.get('date_of_birth', 'Unknown')}")
    print(f"  Sex: {demographics.get('sex', 'Unknown')}")
    print(f"  MRN: {demographics.get('mrn', 'Unknown')}")
    print(f"  Chief Complaint: {entities.get('chief_complaint', 'Unknown')}")

    print(f"\n  Conditions ({len(entities.get('conditions', []))}):")
    for c in entities.get("conditions", []):
        code = c.get("icd10_code", "no code")
        status = c.get("status", "active")
        print(f"    [{code:>8}] {c.get('name', '?')} ({status})")

    print(f"\n  Medications ({len(entities.get('medications', []))}):")
    for m in entities.get("medications", []):
        route = m.get("route", "")
        freq = m.get("frequency", "")
        print(f"    {m.get('name', '?')} {m.get('dosage', '')} {route} {freq} [{m.get('status', 'active')}]")

    print(f"\n  Allergies ({len(entities.get('allergies', []))}):")
    for a in entities.get("allergies", []):
        print(f"    {a.get('allergen', '?')}: {a.get('reaction', '?')} ({a.get('severity', '?')})")

    print(f"\n  Risk Factors ({len(entities.get('risk_factors', []))}):")
    for rf in entities.get("risk_factors", []):
        print(f"    - {rf}")

    # Display validation results
    print(f"\n{'=' * 70}")
    print("FHIR VALIDATION")
    print("=" * 70)
    fhir_resources = result.get("fhir_resources", [])
    valid_count = sum(1 for r in fhir_resources if r.get("valid"))
    print(f"  Resources created: {len(fhir_resources)}")
    print(f"  Valid: {valid_count}")
    print(f"  Overall: {'PASSED' if result.get('validation_passed') else 'FAILED'}")

    for fr in fhir_resources:
        status = "VALID" if fr.get("valid") else "INVALID"
        rt = fr.get("resource_type", "?")
        name = fr.get("resource", {}).get("id", "")
        print(f"    [{status}] {rt} ({name})")
        for err in fr.get("errors", []):
            print(f"      ERROR: {err}")

    # Display ambiguity analysis
    print(f"\n{'=' * 70}")
    print("AMBIGUITY ANALYSIS")
    print("=" * 70)
    ambiguities = result.get("ambiguities", [])
    score = result.get("ambiguity_score", 0)
    print(f"  Ambiguity Score: {score}")
    print(f"  Ambiguities Found: {len(ambiguities)}")
    print(f"  Human Review Needed: {result.get('human_review_needed', False)}")

    if ambiguities:
        print(f"\n  Ambiguities:")
        for a in ambiguities:
            sev = a.get("severity", "?").upper()
            print(f"    [{sev:>6}] {a.get('description', '?')}")
            if a.get("suggestion"):
                print(f"            Suggestion: {a['suggestion']}")

    # Display human review decision
    decision = result.get("human_decision", {})
    if decision:
        print(f"\n{'=' * 70}")
        print("REVIEW DECISION")
        print("=" * 70)
        print(f"  Decision: {decision.get('decision', 'N/A')}")
        if decision.get("reviewer"):
            print(f"  Reviewer: {decision['reviewer']}")
        if decision.get("notes"):
            print(f"  Notes: {decision['notes']}")

    # Display final Bundle summary
    print(f"\n{'=' * 70}")
    print("FHIR BUNDLE OUTPUT")
    print("=" * 70)
    bundle = result.get("final_bundle", {})
    entries = bundle.get("entry", [])
    print(f"  Bundle ID: {bundle.get('id', 'N/A')}")
    print(f"  Type: {bundle.get('type', 'N/A')}")
    print(f"  Entries: {len(entries)}")
    print(f"  Timestamp: {bundle.get('timestamp', 'N/A')}")

    print(f"\n  Entries:")
    for i, entry in enumerate(entries):
        resource = entry.get("resource", {})
        rt = resource.get("resourceType", "?")
        rid = resource.get("id", "?")
        print(f"    [{i}] {rt} ({rid})")

    # Display processing trace
    print(f"\n{'=' * 70}")
    print("PROCESSING TRACE")
    print("=" * 70)
    for log_entry in result.get("processing_log", []):
        step = log_entry.get("step", "?")
        ts = log_entry.get("timestamp", "?")
        # Show key metrics per step
        details: list[str] = []
        for k, v in log_entry.items():
            if k not in ("step", "timestamp"):
                details.append(f"{k}={v}")
        detail_str = ", ".join(details[:4])
        print(f"  [{step:>20}] {detail_str}")

    # Final status
    print(f"\n{'=' * 70}")
    print(f"FINAL STATUS: {result.get('status', 'unknown').upper()}")
    print("=" * 70)

    # Optionally print the full Bundle JSON
    print(f"\n--- Full FHIR Bundle (JSON) ---")
    print(json.dumps(bundle, indent=2, default=str)[:3000])
    if len(json.dumps(bundle)) > 3000:
        print("  ... (truncated)")


def main() -> None:
    """Main entry point."""
    run_demo()


if __name__ == "__main__":
    main()
