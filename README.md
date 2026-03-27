# Agentic Clinical Intake Pipeline

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-c47e3a?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-4f7cac?style=flat-square)
![FHIR R4](https://img.shields.io/badge/FHIR-R4-5a9e8f?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-b85450?style=flat-square)

A LangGraph-based multi-agent pipeline that transforms raw, unstructured clinical notes into validated FHIR R4 Bundles. The system uses specialized agents for entity extraction, FHIR validation, ambiguity detection, and human-in-the-loop review -- handling the full complexity of real-world clinical documentation including uncertain diagnoses, drug interactions, and incomplete patient data.

---

## Architecture

<p align="center">
  <img src="docs/images/pipeline_architecture.png" alt="Pipeline Architecture" width="100%">
</p>

The pipeline is built as a **LangGraph state graph** where each node is a specialized agent. Data flows through a shared `IntakeState` TypedDict, and conditional edges route notes to human review or auto-approval based on ambiguity scores.

```
Raw Note --> Extract --> Validate --> Ambiguity Detection --> [Human Review | Auto Approve] --> FHIR Bundle
                            ^                                        |
                            |_______ Retry (on validation failure) __|
```

---

## Pipeline Stages

### 1. Entity Extraction Agent

**File:** `src/agents/extractor.py`

Parses raw clinical notes to extract structured entities using LLM-powered recognition (or simulated extraction for offline demo).

| Entity Type | Description | Example |
|---|---|---|
| Demographics | Name, DOB, sex, MRN | James Morrison, 1966-05-14, male |
| Conditions | Diagnoses with ICD-10 codes and status | Type 2 diabetes (E11.9), active |
| Medications | Drug, dosage, route, frequency, status | metformin 1000mg PO BID |
| Allergies | Allergen, reaction, severity | Penicillin: anaphylaxis (severe) |
| Risk Factors | Clinical risk indicators | Family history of CAD, obesity |

### 2. FHIR Validation Agent

**File:** `src/agents/validator.py`

Maps extracted entities to FHIR R4 resources and validates each against structural requirements.

- **Patient** -- name, gender, birthDate, identifier
- **Condition** -- ICD-10 coding, clinicalStatus, verificationStatus, subject reference
- **MedicationStatement** -- status, medication concept, dosage with SNOMED-coded route
- **AllergyIntolerance** -- allergen, criticality, reaction severity, patient reference

### 3. Ambiguity Detection Agent

**File:** `src/agents/ambiguity_detector.py`

Analyzes the extracted data for clinical uncertainty and safety concerns.

- **Ambiguous language** -- "rule out," "possibly," "cannot exclude," "differential includes"
- **Missing critical data** -- conditions without ICD-10 codes, medications without dosages
- **Drug interactions** -- warfarin + aspirin, sertraline + tramadol (from local database)
- **Safety conflicts** -- medication-allergy mismatches, polypharmacy flags
- **Scoring** -- weighted ambiguity score (0.0-1.0) with configurable review threshold

### 4. Human Review (Conditional)

**File:** `src/graph.py` (human_review_node)

When ambiguity score exceeds 0.3 or 2+ high-severity issues are detected, the pipeline routes to a human review queue. In production, LangGraph's `interrupt_before` pauses the graph until a clinician approves.

### 5. FHIR Bundle Writer

**File:** `src/agents/bundle_writer.py`

Assembles validated resources into a FHIR R4 transaction Bundle with proper `fullUrl` references, Patient-first ordering, and request metadata.

---

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
git clone https://github.com/your-username/clinical-intake-pipeline.git
cd clinical-intake-pipeline
pip install -r requirements.txt
```

### Environment (Optional)

For LLM-powered extraction, set an OpenAI API key. The pipeline runs in offline demo mode without one.

```bash
export OPENAI_API_KEY="your-key-here"
```

---

## Usage

### CLI Commands

```bash
# Process a single clinical note
python -m src.cli process data/clinical_notes/intake_chest_pain.txt

# Process with verbose output
python -m src.cli process data/clinical_notes/intake_chest_pain.txt -v

# Save the FHIR Bundle to a file
python -m src.cli process data/clinical_notes/intake_chest_pain.txt -o outputs/my_bundle.json

# Batch process all notes in a directory
python -m src.cli batch data/clinical_notes/

# View the human review queue
python -m src.cli review

# Run the interactive demo
python -m src.main
```

### Generate Figures

```bash
python scripts/generate_figures.py
```

---

## Sample Input / Output

### Input: Clinical Note Excerpt

```
PATIENT: James Morrison, 58M
MRN: MRN-2024-00501
DOB: 1966-05-14

CHIEF COMPLAINT:
Chest pain radiating to left arm, onset 2 hours ago.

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
5. Nitroglycerin 0.4mg SL PRN (new)

ALLERGIES:
- Penicillin: anaphylaxis (severe, life-threatening)
```

### Output: FHIR R4 Bundle (abbreviated)

```json
{
  "resourceType": "Bundle",
  "type": "transaction",
  "entry": [
    {
      "resource": {
        "resourceType": "Patient",
        "name": [{"family": "Morrison", "given": ["James"]}],
        "gender": "male",
        "birthDate": "1966-05-14"
      }
    },
    {
      "resource": {
        "resourceType": "Condition",
        "code": {
          "coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "R07.9", "display": "Chest pain, unspecified"}],
          "text": "Acute chest pain"
        },
        "verificationStatus": {"coding": [{"code": "confirmed"}]},
        "subject": {"reference": "urn:uuid:f47ac10b-..."}
      }
    },
    {
      "resource": {
        "resourceType": "MedicationStatement",
        "status": "active",
        "medicationCodeableConcept": {"text": "metformin"},
        "dosage": [{"text": "1000mg oral BID", "route": {"coding": [{"system": "http://snomed.info/sct", "code": "26643006"}]}}]
      }
    },
    {
      "resource": {
        "resourceType": "AllergyIntolerance",
        "code": {"text": "Penicillin"},
        "criticality": "high",
        "reaction": [{"description": "anaphylaxis", "severity": "severe"}]
      }
    }
  ]
}
```

---

## Entity Extraction Results

<p align="center">
  <img src="docs/images/entity_extraction_stats.png" alt="Entity Extraction Stats" width="85%">
</p>

The pipeline processed 8 synthetic clinical notes spanning emergency, psychiatric, pediatric, geriatric, trauma, obstetric, substance use, and ambiguous presentations. Across all notes:

- **33 conditions** extracted with ICD-10 codes (where available in local database)
- **31 medications** with dosage, route, and frequency
- **9 allergies** with severity and reaction classification
- **34 risk factors** identified for clinical decision support

---

## Ambiguity Detection

<p align="center">
  <img src="docs/images/ambiguity_scores.png" alt="Ambiguity Scores" width="85%">
</p>

The ambiguity detection agent analyzes each note for uncertain clinical language, missing data, and safety concerns. Notes scoring above the 0.30 threshold are routed to human review.

| Note | Score | Review | Key Findings |
|---|---|---|---|
| Ambiguous | 0.95 | YES | Missing name, DOB, MRN; vague medications; unknown allergen |
| Geriatric | 0.55 | YES | Warfarin + aspirin interaction; polypharmacy (9 meds) |
| Chest Pain | 0.45 | YES | "Rule out ACS"; suspected CAD (provisional) |
| Pregnancy | 0.35 | YES | Evolving preeclampsia; suboptimal insulin control |
| Substance | 0.30 | no | Missing ICD-10 for Hepatitis C |
| Depression | 0.25 | no | Missing ICD-10 for Insomnia |
| Pediatric | 0.20 | no | Pediatric dosing verification flag |
| Trauma | 0.15 | no | Possible scaphoid fracture (watchful) |

---

## FHIR Resource Distribution

<p align="center">
  <img src="docs/images/fhir_resource_breakdown.png" alt="FHIR Resource Breakdown" width="70%">
</p>

All generated resources pass FHIR R4 structural validation with a **100% validation pass rate**. The pipeline uses:

- **ICD-10-CM** for condition coding (via local lookup database with 35+ codes)
- **SNOMED CT** for medication route coding
- **HL7 FHIR CodeSystems** for clinical status and verification status

---

## Pipeline Performance

<p align="center">
  <img src="docs/images/pipeline_timing.png" alt="Pipeline Timing" width="85%">
</p>

The trace above shows processing of the chest pain note. Human review is the dominant stage (2324ms) because it simulates clinician interaction. In production, this would be an asynchronous pause. The extraction, validation, ambiguity detection, and bundle writing stages complete in under 250ms each.

| Metric | Value |
|---|---|
| Average processing time | 2.8 seconds per note |
| Fastest note | intake_trauma.txt (1.9s) |
| Slowest note | intake_ambiguous.txt (4.1s) |
| Validation pass rate | 100% |
| Retry count | 0 |

---

## Design Decisions

### Why LangGraph?

The clinical intake workflow has multiple decision points (urgency routing, validation gates, human review), retry loops (re-extraction on validation failure), and persistent state needs (checkpointing for human review). LangGraph provides all of these natively through its `StateGraph` with conditional edges and `interrupt_before` support, where a plain LangChain chain would require manual state management and fragile conditional logic.

### Why Multi-Agent Architecture?

Each agent has a single, well-defined responsibility:

- **Extractor** focuses on accurate entity recognition
- **Validator** focuses on FHIR compliance
- **Ambiguity Detector** focuses on safety and uncertainty
- **Bundle Writer** focuses on output assembly

This separation means each agent can be tested, evaluated, and improved independently. A monolithic prompt that does everything would be harder to debug and more prone to cascading failures.

### Why Simulated Extraction?

The pipeline includes pre-computed extractions for all 8 synthetic notes so it runs without an API key. This makes the project reproducible, testable, and demonstrable without incurring API costs. In production, the simulated layer is replaced by a `ChatOpenAI` call with the same prompts.

### State Design

The `IntakeState` TypedDict is the most critical architectural decision. It defines every field that flows through the graph. Each node reads the full state and returns a partial update. This pattern ensures:

- Nodes are pure functions (input state -> output update)
- State accumulates across the pipeline without mutation
- Any node can be swapped or tested in isolation

---

## Challenges

### Handling Ambiguous Clinical Language

Clinical notes are inherently ambiguous. "Rule out MI" does not mean the patient has an MI -- it means MI is in the differential. The ambiguity detector must distinguish between confirmed diagnoses, suspected conditions, and conditions being ruled out. This is handled through pattern matching, confidence scoring, and clinical status mapping (FHIR's `verificationStatus`: confirmed vs. provisional vs. refuted).

### FHIR Compliance at Scale

FHIR R4 has strict structural requirements. A `Condition` without a `subject` reference is invalid. A `MedicationStatement` with an unrecognized `status` value is invalid. The validator catches these before they reach the Bundle, ensuring the output is always structurally valid even when the clinical content has ambiguities.

### Drug Interaction Detection Without External APIs

Rather than depending on external drug interaction databases (which require licensing), the pipeline includes a curated local database of 12 clinically significant interactions. This covers common high-risk combinations (warfarin + NSAIDs, SSRIs + tramadol, metformin + contrast dye) while keeping the system self-contained.

### Error Recovery

When extraction fails or validation catches errors, the pipeline retries with modified prompts (up to 2 attempts). After max retries, it produces a partial output with clear flags about what is missing, rather than failing completely. In clinical systems, partial data with clear warnings is more useful than no data at all.

---

## What I Learned

1. **State design is the most important architectural decision.** The TypedDict that defines the pipeline state determines every node's interface. Getting it right required several iterations to balance completeness with simplicity.

2. **FHIR is complex but structured.** The strictness of FHIR schemas is actually helpful -- it catches extraction errors that would otherwise propagate silently through the pipeline.

3. **Ambiguity detection is harder than extraction.** Knowing that something is uncertain requires deeper reasoning than simply extracting what is stated. Pattern matching catches common hedging language, but true clinical ambiguity often requires understanding the broader clinical context.

4. **Human-in-the-loop is essential, not optional.** For clinical AI, there must always be a path to human review. Designing the system to support this from the start (via LangGraph's interrupt mechanism) produces a much cleaner architecture than bolting it on later.

5. **Retry logic prevents brittle pipelines.** LLMs are non-deterministic. A pipeline that fails on the first validation error is useless in production. Retry with targeted corrections makes the system robust to transient extraction failures.

6. **Separation of concerns enables independent evaluation.** Because each agent is isolated, extraction accuracy, validation coverage, and ambiguity detection recall can each be measured and improved without affecting the others.

---

## FHIR Validation Status

The pipeline achieves a **100% structural validation pass rate** using custom validation logic in `src/tools.py`. This validates required fields, enum values, reference consistency, and resource structure against FHIR R4 requirements.

**Important:** This is self-validation, not official conformance testing. The pipeline has not been validated against:

- **HL7 FHIR Validator** (Java CLI) -- the reference implementation for FHIR conformance
- **Inferno Test Suite** -- the ONC-required testing tool for FHIR interoperability
- **FHIR StructureDefinition profiles** -- only simplified schemas are used (see `schemas/`)

**Current self-validation covers:**

| Check | Implemented | Notes |
|---|---|---|
| Required field presence | Yes | Patient.name, Condition.subject, etc. |
| Enum value validation | Yes | gender, status, clinicalStatus, criticality |
| Reference consistency | Yes | All resources reference the Patient |
| Bundle structure | Yes | type, entry[].resource, entry[].request |
| CodeSystem URI format | Partial | Uses correct URIs but does not validate code membership |
| Profile conformance | No | No StructureDefinition-based validation |
| Cross-resource referential integrity | Partial | Within a single Bundle only |

**Production path:** Run generated Bundles through the [HL7 FHIR Validator](https://confluence.hl7.org/display/FHIR/Using+the+FHIR+Validator) (`java -jar validator_cli.jar output.json -version 4.0.1`) and resolve any conformance gaps before claiming interoperability compliance.

---

## Drug Interaction Database

The pipeline includes a local database of **12 clinically significant drug interactions** in `src/tools.py`. This is intentionally minimal and suitable for demonstration purposes only.

**Current coverage:**

| Pair | Severity | Risk |
|---|---|---|
| warfarin + aspirin | major | Increased bleeding risk |
| warfarin + ibuprofen | major | Increased bleeding risk with NSAIDs |
| lisinopril + potassium chloride | major | Hyperkalemia |
| lisinopril + spironolactone | major | Hyperkalemia |
| metformin + contrast dye | major | Lactic acidosis |
| sertraline + tramadol | major | Serotonin syndrome |
| fluoxetine + tramadol | major | Serotonin syndrome |
| atorvastatin + clarithromycin | major | CYP3A4 inhibition |
| metoprolol + verapamil | major | Severe bradycardia |
| lithium + lisinopril | major | Elevated lithium levels |
| aspirin + ibuprofen | moderate | Reduced antiplatelet effect |
| metformin + alcohol | moderate | Lactic acidosis risk |

**Limitations:** 12 interactions cannot cover clinical practice. Production drug databases contain 10,000+ interaction pairs. This database should not be used for clinical decision-making.

**Integration plan:**

1. **RxNorm API** (NLM) -- normalize medication names to RxCUI codes for consistent matching
2. **NLM Drug Interaction API** -- query the DrugBank-backed interaction database via RxCUI pairs
3. **OpenFDA Drug Adverse Events** -- supplement with real-world adverse event signal data
4. **Local caching** -- cache frequently queried pairs to reduce API latency during pipeline execution

---

## Clinical Standards

### SNOMED CT Coding Gap

The pipeline currently uses **ICD-10-CM** for condition coding and **SNOMED CT** only for medication route coding. Production FHIR implementations typically require dual coding:

- **SNOMED CT** for clinical findings and problem lists (the clinical representation)
- **ICD-10-CM** for billing and administrative reporting (the administrative representation)

The `Condition.code` resources should include both `http://snomed.info/sct` and `http://hl7.org/fhir/sid/icd-10-cm` codings. This requires a SNOMED CT terminology service or a local crosswalk table mapping ICD-10 codes to SNOMED concepts.

### LOINC Codes for Lab Observations

Clinical notes in the dataset reference lab values (troponin, HbA1c, WBC, BMP) but the pipeline does not extract these as FHIR `Observation` resources with LOINC codes. In a complete intake pipeline, lab mentions should produce:

- `Observation` resources with `code` from the LOINC system (`http://loinc.org`)
- Appropriate `valueQuantity` with UCUM units
- `referenceRange` for abnormal value flagging

### Terminology Validation

ICD-10 codes are assigned via a local lookup table (`CONDITION_TO_ICD10` in `src/tools.py`) and are not validated against the full ICD-10-CM codebook. Production systems should integrate a FHIR terminology service supporting the `$validate-code` operation to confirm that assigned codes are valid and clinically appropriate.

---

## Human-in-the-Loop Design

### How It Works

The pipeline uses LangGraph's `interrupt_before` mechanism to pause execution at the human review node when clinical ambiguity exceeds safety thresholds. The review routing logic is:

```
IF ambiguity_score >= 0.30 OR high_severity_count >= 2:
    route -> human_review (graph pauses)
ELSE:
    route -> auto_approve (graph continues)
```

In a production LangGraph deployment, the graph compiles with:

```python
app = graph.compile(
    checkpointer=MemorySaver(),          # persists state across interrupts
    interrupt_before=["human_review"],    # pauses before this node
)
```

When the graph pauses, the state (including all extracted entities, validation results, and ambiguity flags) is persisted to the checkpoint store. A clinician can then:

1. Review the flagged ambiguities and their severity
2. Approve, reject, or modify the extracted data
3. Resume the graph, which continues to bundle assembly

### Current Limitation

The demo currently **auto-approves all human review cases** via a simulated reviewer (`human_review_node` in `src/graph.py`). This means:

- The routing logic is exercised and tested (ambiguity thresholds work correctly)
- The graph structure supports interruption (the node boundary exists)
- But no actual human judgment is applied to flagged cases

### Production Vision

The full human-in-the-loop implementation would include:

- **Checkpoint persistence** using PostgreSQL (via `langgraph-checkpoint-postgres`) for durable state across service restarts
- **Review UI** (Streamlit or web app) displaying flagged ambiguities, original note context, and extracted entities side-by-side
- **Role-based access** so that only authorized clinicians can approve clinical data
- **Audit logging** of every review decision with reviewer identity, timestamp, and rationale
- **Timeout handling** for cases that remain in the review queue beyond a configurable SLA

---

## Known Limitations

| Limitation | Impact | Mitigation Path |
|---|---|---|
| **Simulated extraction** | Entity extraction uses pre-computed results, not live LLM calls. The hardest part of the pipeline (NLP on unstructured text) is bypassed in demo mode. | Add a `--live` flag that calls `ChatOpenAI` with the prompts in `src/prompts.py`. The simulated mode remains for offline testing. |
| **Limited drug interaction database** | Only 12 interactions are checked. Clinically dangerous combinations outside this set will not be flagged. | Integrate RxNorm API and NLM Drug Interaction API (see Drug Interaction Database section above). |
| **No patient matching** | Processing the same patient twice creates duplicate Patient resources. No MRN lookup or demographic matching is performed. | Implement probabilistic patient matching (name + DOB + MRN) or integrate with a Master Patient Index (MPI). |
| **Single note format** | Only plain-text `.txt` files are supported. HL7 CDA documents, PDFs, and structured intake forms are not handled. | Add format-specific parsers with a common extraction interface. PDF support requires OCR (e.g., Tesseract or AWS Textract). |
| **No SNOMED CT for conditions** | Conditions are coded with ICD-10-CM only; SNOMED CT clinical findings codes are not assigned. | Add a SNOMED CT lookup table or terminology service integration. |
| **No LOINC for lab values** | Lab results mentioned in notes are not extracted as FHIR Observation resources. | Extend the extraction schema and add an Observation resource builder. |
| **Self-validated FHIR only** | FHIR validation uses custom logic, not the official HL7 FHIR Validator. | Run outputs through the HL7 FHIR Validator CLI and fix conformance gaps. |
| **Auto-approved human review** | The human review node simulates approval rather than pausing for real clinician input. | Deploy with LangGraph's `interrupt_before` and a review UI (see Human-in-the-Loop Design section). |

---

## Testing

The project includes a comprehensive test suite covering all pipeline components:

```bash
# Run the full test suite
python -m pytest tests/ -v

# Run tests for a specific module
python -m pytest tests/test_tools.py -v
python -m pytest tests/test_graph.py -v
```

**Test coverage by module:**

| Test File | Tests | Covers |
|---|---|---|
| `test_state.py` | 16 | IntakeState creation, defaults, TypedDict structure |
| `test_tools.py` | 46 | ICD-10 lookup, drug interaction checking, FHIR resource validation |
| `test_extractor.py` | 22 | Note type identification, entity extraction, ICD-10 enrichment |
| `test_validator.py` | 40 | FHIR resource builders (Patient, Condition, MedicationStatement, AllergyIntolerance), validation node |
| `test_ambiguity_detector.py` | 36 | Ambiguous language detection, missing data flags, conflict detection, scoring, review routing |
| `test_bundle_writer.py` | 16 | Bundle entry construction, Patient-first ordering, reference rewriting, status handling |
| `test_graph.py` | 35 | Conditional edge routing, retry logic, human review node, auto-approve, full pipeline integration |
| `test_audit_logger.py` | 22 | Structured JSON logging, clinical event formatting, log level handling |
| **Total** | **232** | |

---

## Clinical Audit Logging

**File:** `src/audit_logger.py`

The pipeline includes a structured logging module designed for clinical audit trails. Each log entry is emitted as a JSON line with fields suitable for regulatory compliance:

```json
{
  "timestamp": "2024-03-20T16:45:00.000000+00:00",
  "level": "WARNING",
  "logger": "clinical_intake_pipeline",
  "message": "Ambiguity detection completed (score=0.55)",
  "note_id": "intake_geriatric",
  "pipeline_step": "ambiguity_detection",
  "clinical_event": {
    "step": "ambiguity_detection",
    "note_id": "intake_geriatric",
    "ambiguity_score": 0.55,
    "ambiguities_found": 6,
    "high_severity_count": 1,
    "human_review_needed": true
  }
}
```

The logger provides convenience functions for each pipeline stage: `log_extraction_event`, `log_validation_event`, `log_ambiguity_event`, `log_human_review_event`, `log_bundle_event`, and `log_error_event`. In production, these logs would be shipped to a centralized aggregation system and retained per HIPAA requirements (minimum 6 years).

---

## Project Structure

```
clinical-intake-pipeline/
  README.md
  LICENSE
  requirements.txt
  .gitignore
  schemas/
    fhir_patient.json          # FHIR R4 Patient schema
    fhir_condition.json        # FHIR R4 Condition schema
    fhir_medication.json       # FHIR R4 MedicationStatement schema
    fhir_bundle.json           # FHIR R4 Bundle schema
  src/
    __init__.py
    state.py                   # LangGraph state definition (IntakeState)
    graph.py                   # Main pipeline graph with conditional routing
    tools.py                   # ICD-10 lookup, drug interactions, FHIR validation
    prompts.py                 # All agent prompt templates
    cli.py                     # CLI (process, batch, review)
    main.py                    # Demo entry point
    audit_logger.py            # Structured JSON logging for clinical audit trail
    agents/
      __init__.py
      extractor.py             # Entity extraction agent
      validator.py             # FHIR validation agent
      ambiguity_detector.py    # Ambiguity detection agent
      bundle_writer.py         # FHIR Bundle assembly agent
  data/
    clinical_notes/            # 8 synthetic clinical notes
  outputs/
    sample_bundle_chest_pain.json
    sample_bundle_depression.json
    pipeline_trace.json
    ambiguity_report.json
    batch_summary.md
  scripts/
    generate_figures.py        # Creates docs/images/ visualizations
  docs/
    images/                    # Generated PNG figures
  tests/
    conftest.py                # Shared fixtures and test data
    test_state.py              # IntakeState tests
    test_tools.py              # ICD-10, drug interactions, FHIR validation tests
    test_extractor.py          # Entity extraction tests
    test_validator.py          # FHIR resource builder and validation tests
    test_ambiguity_detector.py # Ambiguity detection and scoring tests
    test_bundle_writer.py      # Bundle assembly tests
    test_graph.py              # Pipeline integration tests
    test_audit_logger.py       # Structured logging tests
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
