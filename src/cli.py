"""
Command-line interface for the Clinical Intake Pipeline.

Provides commands to process single notes, batch-process directories,
and review the human review queue.

Usage:
    python -m src.cli process data/clinical_notes/intake_chest_pain.txt
    python -m src.cli batch data/clinical_notes/
    python -m src.cli review
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# We use a simple argparse-based CLI that mirrors Click's interface
# so the code runs without installing Click as a hard dependency.
import argparse

from .state import create_initial_state
from .graph import build_graph


def _format_bundle_summary(state: dict[str, Any]) -> str:
    """Format a summary of the pipeline results."""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("PIPELINE RESULTS")
    lines.append("=" * 60)

    # Patient info
    entities = state.get("extracted_entities", {})
    demographics = entities.get("demographics", {})
    lines.append(f"\n  Patient: {demographics.get('name', 'Unknown')}")
    lines.append(f"  DOB: {demographics.get('date_of_birth', 'Unknown')}")
    lines.append(f"  Sex: {demographics.get('sex', 'Unknown')}")

    # Conditions
    conditions = entities.get("conditions", [])
    lines.append(f"\n  Conditions ({len(conditions)}):")
    for c in conditions:
        code = c.get("icd10_code", "no code")
        status = c.get("status", "")
        lines.append(f"    - {c.get('name', '?')} [{code}] ({status})")

    # Medications
    medications = entities.get("medications", [])
    lines.append(f"\n  Medications ({len(medications)}):")
    for m in medications:
        lines.append(f"    - {m.get('name', '?')} {m.get('dosage', '')} {m.get('frequency', '')}")

    # Allergies
    allergies = entities.get("allergies", [])
    lines.append(f"\n  Allergies ({len(allergies)}):")
    for a in allergies:
        lines.append(f"    - {a.get('allergen', '?')}: {a.get('reaction', '?')} ({a.get('severity', '?')})")

    # Validation
    lines.append(f"\n  Validation: {'PASSED' if state.get('validation_passed') else 'FAILED'}")
    for err_group in state.get("validation_errors", []):
        for err in err_group.get("errors", []):
            lines.append(f"    ERROR: {err}")

    # Ambiguity
    ambiguities = state.get("ambiguities", [])
    score = state.get("ambiguity_score", 0)
    lines.append(f"\n  Ambiguity Score: {score}")
    lines.append(f"  Ambiguities Found: {len(ambiguities)}")
    lines.append(f"  Human Review Needed: {state.get('human_review_needed', False)}")

    for a in ambiguities:
        sev = a.get("severity", "?")
        desc = a.get("description", "?")
        lines.append(f"    [{sev.upper()}] {desc}")

    # Bundle
    bundle = state.get("final_bundle", {})
    entry_count = len(bundle.get("entry", []))
    lines.append(f"\n  FHIR Bundle: {entry_count} entries")
    lines.append(f"  Status: {state.get('status', 'unknown')}")

    # Processing log
    lines.append(f"\n  Processing Steps:")
    for log in state.get("processing_log", []):
        step = log.get("step", "?")
        lines.append(f"    [{step}]")

    return "\n".join(lines)


def cmd_process(args: argparse.Namespace) -> None:
    """Process a single clinical note."""
    file_path = Path(args.file)
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)

    print(f"Processing: {file_path.name}")
    raw_note = file_path.read_text(encoding="utf-8")

    state = create_initial_state(
        raw_note=raw_note,
        note_id=file_path.stem,
        source_file=str(file_path),
    )

    graph = build_graph()
    verbose = getattr(args, "verbose", False)

    if verbose:
        print("\nPipeline steps:")

    result = graph.invoke(state, verbose=verbose)

    # Display results
    print(_format_bundle_summary(result))

    # Optionally save bundle
    if getattr(args, "output", None):
        output_path = Path(args.output)
        bundle = result.get("final_bundle", {})
        output_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        print(f"\n  Bundle saved to: {output_path}")


def cmd_batch(args: argparse.Namespace) -> None:
    """Process all clinical notes in a directory."""
    dir_path = Path(args.directory)
    if not dir_path.is_dir():
        print(f"Error: Directory not found: {dir_path}")
        sys.exit(1)

    note_files = sorted(dir_path.glob("*.txt"))
    if not note_files:
        print(f"No .txt files found in: {dir_path}")
        sys.exit(1)

    print(f"Batch processing {len(note_files)} notes from: {dir_path}")
    print("=" * 60)

    graph = build_graph()
    results: list[dict[str, Any]] = []

    for file_path in note_files:
        print(f"\n  Processing: {file_path.name}...", end="", flush=True)

        raw_note = file_path.read_text(encoding="utf-8")
        state = create_initial_state(
            raw_note=raw_note,
            note_id=file_path.stem,
            source_file=str(file_path),
        )

        result = graph.invoke(state)
        results.append({
            "file": file_path.name,
            "status": result.get("status", "unknown"),
            "conditions": len(result.get("extracted_entities", {}).get("conditions", [])),
            "medications": len(result.get("extracted_entities", {}).get("medications", [])),
            "ambiguity_score": result.get("ambiguity_score", 0),
            "human_review": result.get("human_review_needed", False),
            "bundle_entries": len(result.get("final_bundle", {}).get("entry", [])),
        })

        print(f" {result.get('status', 'unknown')}")

    # Print summary table
    print(f"\n{'=' * 60}")
    print("BATCH SUMMARY")
    print("=" * 60)
    print(f"  {'File':<35} {'Status':<20} {'Conditions':<12} {'Review'}")
    print(f"  {'-'*35} {'-'*20} {'-'*12} {'-'*8}")

    for r in results:
        print(
            f"  {r['file']:<35} {r['status']:<20} "
            f"{r['conditions']:<12} {'YES' if r['human_review'] else 'no'}"
        )

    # Stats
    total = len(results)
    completed = sum(1 for r in results if "completed" in r["status"])
    needs_review = sum(1 for r in results if r["human_review"])
    avg_ambiguity = sum(r["ambiguity_score"] for r in results) / total if total else 0

    print(f"\n  Total: {total}")
    print(f"  Completed: {completed}")
    print(f"  Needs Review: {needs_review}")
    print(f"  Avg Ambiguity Score: {avg_ambiguity:.2f}")


def cmd_review(args: argparse.Namespace) -> None:
    """Show items in the human review queue (demo)."""
    print("=" * 60)
    print("HUMAN REVIEW QUEUE")
    print("=" * 60)
    print("\n  No items currently in the review queue.")
    print("  (In production, this would query the checkpoint store")
    print("   for graphs paused at the human_review node.)")
    print("\n  To generate review items, process notes with high ambiguity:")
    print("    python -m src.cli process data/clinical_notes/intake_ambiguous.txt")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="clinical-intake",
        description="Agentic Clinical Intake Pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # process command
    process_parser = subparsers.add_parser("process", help="Process a single clinical note")
    process_parser.add_argument("file", help="Path to the clinical note file")
    process_parser.add_argument("-o", "--output", help="Save Bundle JSON to file")
    process_parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    # batch command
    batch_parser = subparsers.add_parser("batch", help="Process all notes in a directory")
    batch_parser.add_argument("directory", help="Path to directory containing .txt files")

    # review command
    subparsers.add_parser("review", help="Show items in human review queue")

    args = parser.parse_args()

    if args.command == "process":
        cmd_process(args)
    elif args.command == "batch":
        cmd_batch(args)
    elif args.command == "review":
        cmd_review(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
