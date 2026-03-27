#!/usr/bin/env python3
"""
Generate visualization figures for the Clinical Intake Pipeline README.

Reads actual data from outputs/ to create publication-quality charts
with a dark theme and the project's color palette.

Usage:
    python scripts/generate_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ===================================================================
# Color Palette & Theme
# ===================================================================

PRIMARY = "#c47e3a"
ACCENT_BLUE = "#4f7cac"
ACCENT_TEAL = "#5a9e8f"
ACCENT_RED = "#b85450"
BG_DARK = "#1a1a2e"
BG_CARD = "#16213e"
TEXT_LIGHT = "#e0e0e0"
TEXT_DIM = "#8892a0"
GRID_COLOR = "#2a2a4a"

PALETTE = [PRIMARY, ACCENT_BLUE, ACCENT_TEAL, ACCENT_RED, "#d4a574", "#7ab5d6", "#85c4b3", "#d48a87"]

plt.rcParams.update({
    "figure.facecolor": BG_DARK,
    "axes.facecolor": BG_CARD,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_LIGHT,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.alpha": 0.3,
    "text.color": TEXT_LIGHT,
    "xtick.color": TEXT_DIM,
    "ytick.color": TEXT_DIM,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": BG_DARK,
    "savefig.pad_inches": 0.3,
})

# ===================================================================
# Paths
# ===================================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
IMAGES = ROOT / "docs" / "images"
IMAGES.mkdir(parents=True, exist_ok=True)


# ===================================================================
# Figure 1: Pipeline Architecture Diagram
# ===================================================================

def generate_pipeline_architecture() -> None:
    """Create a LangGraph pipeline architecture diagram."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    fig.patch.set_facecolor(BG_DARK)

    stages = [
        (1.0, 2.5, "Raw\nClinical Note", "#6b7b8d", 1.6, 1.0),
        (3.5, 2.5, "Entity\nExtraction", PRIMARY, 1.6, 1.0),
        (6.0, 2.5, "FHIR\nValidation", ACCENT_BLUE, 1.6, 1.0),
        (8.5, 2.5, "Ambiguity\nDetection", ACCENT_TEAL, 1.6, 1.0),
        (11.0, 3.5, "Human\nReview", ACCENT_RED, 1.6, 0.8),
        (11.0, 1.5, "Auto\nApprove", ACCENT_TEAL, 1.6, 0.8),
        (13.0, 2.5, "FHIR\nBundle", PRIMARY, 1.4, 1.0),
    ]

    for x, y, label, color, w, h in stages:
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor=TEXT_LIGHT,
            linewidth=1.2,
            alpha=0.9,
        )
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")

    arrows = [
        (1.8, 2.5, 2.7, 2.5),
        (4.3, 2.5, 5.2, 2.5),
        (6.8, 2.5, 7.7, 2.5),
        (9.3, 2.8, 10.2, 3.4),
        (9.3, 2.2, 10.2, 1.6),
        (11.8, 3.3, 12.3, 2.8),
        (11.8, 1.7, 12.3, 2.2),
    ]

    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", color=TEXT_DIM,
                                     lw=1.5, connectionstyle="arc3,rad=0.0"))

    ax.text(9.7, 3.6, "ambiguous", fontsize=7, color=TEXT_DIM, ha="center", style="italic")
    ax.text(9.7, 1.4, "clear", fontsize=7, color=TEXT_DIM, ha="center", style="italic")

    ax.text(7.0, 4.7, "Agentic Clinical Intake Pipeline -- LangGraph Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color=TEXT_LIGHT)

    fig.savefig(IMAGES / "pipeline_architecture.png")
    plt.close(fig)
    print(f"  [OK] pipeline_architecture.png")


# ===================================================================
# Figure 2: Entity Extraction Stats
# ===================================================================

def generate_entity_extraction_stats() -> None:
    """Bar chart of extracted entity counts from sample bundles."""
    chest_pain = json.loads((OUTPUTS / "sample_bundle_chest_pain.json").read_text())
    depression = json.loads((OUTPUTS / "sample_bundle_depression.json").read_text())

    def count_types(bundle: dict) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in bundle.get("entry", []):
            rt = entry.get("resource", {}).get("resourceType", "Unknown")
            counts[rt] = counts.get(rt, 0) + 1
        return counts

    cp_counts = count_types(chest_pain)
    dep_counts = count_types(depression)

    categories = ["Patient", "Condition", "MedicationStatement", "AllergyIntolerance"]
    short_labels = ["Patient", "Condition", "Medication\nStatement", "Allergy\nIntolerance"]
    cp_vals = [cp_counts.get(c, 0) for c in categories]
    dep_vals = [dep_counts.get(c, 0) for c in categories]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = range(len(categories))
    bar_width = 0.35

    bars1 = ax.bar([i - bar_width / 2 for i in x], cp_vals, bar_width,
                   label="Chest Pain (Morrison)", color=PRIMARY, edgecolor=BG_DARK, linewidth=0.5)
    bars2 = ax.bar([i + bar_width / 2 for i in x], dep_vals, bar_width,
                   label="Depression (Kim)", color=ACCENT_BLUE, edgecolor=BG_DARK, linewidth=0.5)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, str(int(h)),
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=PRIMARY)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, str(int(h)),
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=ACCENT_BLUE)

    ax.set_xticks(list(x))
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylabel("Count")
    ax.set_title("Extracted FHIR Resources by Type")
    ax.legend(loc="upper right", facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    ax.set_ylim(0, max(max(cp_vals), max(dep_vals)) + 1.5)

    fig.savefig(IMAGES / "entity_extraction_stats.png")
    plt.close(fig)
    print(f"  [OK] entity_extraction_stats.png")


# ===================================================================
# Figure 3: Ambiguity Scores
# ===================================================================

def generate_ambiguity_scores() -> None:
    """Horizontal bar chart of ambiguity scores per clinical note."""
    report = json.loads((OUTPUTS / "ambiguity_report.json").read_text())
    notes = report["by_note"]

    labels = [n["note_id"].replace("intake_", "").replace("_", " ").title() for n in notes]
    scores = [n["ambiguity_score"] for n in notes]
    review = [n["human_review_needed"] for n in notes]

    colors = [ACCENT_RED if r else ACCENT_TEAL for r in review]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    y_pos = range(len(labels))
    bars = ax.barh(y_pos, scores, color=colors, edgecolor=BG_DARK, linewidth=0.5, height=0.6)

    ax.axvline(x=0.3, color=TEXT_DIM, linestyle="--", alpha=0.5, linewidth=1)
    ax.text(0.31, len(labels) - 0.3, "Review\nThreshold", fontsize=8, color=TEXT_DIM, va="top")

    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax.text(score + 0.02, i, f"{score:.2f}", va="center", fontsize=10,
                fontweight="bold", color=colors[i])

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Ambiguity Score (0.0 = clear, 1.0 = highly ambiguous)")
    ax.set_title("Ambiguity Scores by Clinical Note")
    ax.set_xlim(0, 1.15)
    ax.invert_yaxis()

    legend_elements = [
        mpatches.Patch(facecolor=ACCENT_RED, label="Human Review Required"),
        mpatches.Patch(facecolor=ACCENT_TEAL, label="Auto-Approved"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

    fig.savefig(IMAGES / "ambiguity_scores.png")
    plt.close(fig)
    print(f"  [OK] ambiguity_scores.png")


# ===================================================================
# Figure 4: FHIR Resource Breakdown (Donut Chart)
# ===================================================================

def generate_fhir_resource_breakdown() -> None:
    """Donut chart showing distribution of FHIR resource types across both bundles."""
    chest_pain = json.loads((OUTPUTS / "sample_bundle_chest_pain.json").read_text())
    depression = json.loads((OUTPUTS / "sample_bundle_depression.json").read_text())

    combined: dict[str, int] = {}
    for bundle in [chest_pain, depression]:
        for entry in bundle.get("entry", []):
            rt = entry.get("resource", {}).get("resourceType", "Unknown")
            combined[rt] = combined.get(rt, 0) + 1

    labels = list(combined.keys())
    sizes = list(combined.values())
    colors = [PRIMARY, ACCENT_BLUE, ACCENT_TEAL, ACCENT_RED][:len(labels)]

    fig, ax = plt.subplots(figsize=(8, 6))

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct=lambda pct: f"{pct:.0f}%\n({int(round(pct / 100 * sum(sizes)))})",
        startangle=90,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor=BG_DARK, linewidth=2),
        textprops=dict(color=TEXT_LIGHT, fontsize=10),
    )

    for autotext in autotexts:
        autotext.set_fontsize(9)
        autotext.set_fontweight("bold")
        autotext.set_color("white")

    centre_circle = plt.Circle((0, 0), 0.55, fc=BG_DARK)
    ax.add_artist(centre_circle)
    ax.text(0, 0, f"{sum(sizes)}\nTotal\nResources",
            ha="center", va="center", fontsize=13, fontweight="bold", color=TEXT_LIGHT)

    ax.set_title("FHIR Resource Type Distribution\n(Combined: Chest Pain + Depression Bundles)")

    fig.savefig(IMAGES / "fhir_resource_breakdown.png")
    plt.close(fig)
    print(f"  [OK] fhir_resource_breakdown.png")


# ===================================================================
# Figure 5: Pipeline Timing
# ===================================================================

def generate_pipeline_timing() -> None:
    """Horizontal bar chart of pipeline stage durations from trace data."""
    trace = json.loads((OUTPUTS / "pipeline_trace.json").read_text())
    steps = trace["steps"]

    labels = [s["step"].replace("_", " ").title() for s in steps]
    durations = [s["duration_ms"] for s in steps]
    statuses = [s.get("status", "unknown") for s in steps]

    step_colors = {
        "Extract": PRIMARY,
        "Validate": ACCENT_BLUE,
        "Ambiguity Detection": ACCENT_TEAL,
        "Human Review": ACCENT_RED,
        "Bundle Writer": "#d4a574",
    }
    colors = [step_colors.get(label, TEXT_DIM) for label in labels]

    fig, ax = plt.subplots(figsize=(10, 4.5))

    y_pos = range(len(labels))
    bars = ax.barh(y_pos, durations, color=colors, edgecolor=BG_DARK, linewidth=0.5, height=0.55)

    for i, (bar, dur) in enumerate(zip(bars, durations)):
        ax.text(dur + 30, i, f"{dur}ms", va="center", fontsize=10,
                fontweight="bold", color=colors[i])

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Duration (milliseconds)")
    ax.set_title("Pipeline Stage Timing (Chest Pain Note)")
    ax.invert_yaxis()

    total = trace["total_duration_ms"]
    ax.text(0.98, 0.02, f"Total: {total}ms ({total/1000:.1f}s)",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, color=TEXT_DIM, style="italic")

    fig.savefig(IMAGES / "pipeline_timing.png")
    plt.close(fig)
    print(f"  [OK] pipeline_timing.png")


# ===================================================================
# Main
# ===================================================================

def main() -> None:
    """Generate all figures."""
    print("Generating figures for Clinical Intake Pipeline...")
    print(f"  Output directory: {IMAGES}")
    print()

    generate_pipeline_architecture()
    generate_entity_extraction_stats()
    generate_ambiguity_scores()
    generate_fhir_resource_breakdown()
    generate_pipeline_timing()

    print()
    print(f"Done. {len(list(IMAGES.glob('*.png')))} figures saved to {IMAGES}/")


if __name__ == "__main__":
    main()
