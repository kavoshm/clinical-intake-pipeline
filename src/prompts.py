"""
Prompt templates for each agent in the clinical intake pipeline.

All prompts are defined as constants here for easy management, versioning,
and evaluation. Each prompt is designed for a specific agent and includes
structured output instructions.
"""

from __future__ import annotations


# ===================================================================
# Entity Extraction Prompts
# ===================================================================

EXTRACTION_SYSTEM_PROMPT = """\
You are a clinical entity extraction specialist. Your job is to extract
structured clinical information from raw clinical notes with high accuracy.

You must extract ALL of the following categories:

1. DEMOGRAPHICS: patient name, date of birth, sex/gender, MRN
2. CONDITIONS: all diagnoses and clinical conditions, including:
   - Active conditions
   - Chronic conditions
   - Suspected/differential diagnoses (mark as "suspected")
   - Historical/resolved conditions (mark as "resolved")
3. MEDICATIONS: all current and recent medications, including:
   - Drug name (generic preferred)
   - Dosage
   - Frequency
   - Route of administration
   - Status (active, discontinued, PRN)
   - Reason if stated
4. ALLERGIES: all allergies and adverse reactions, including:
   - Allergen
   - Reaction type
   - Severity (mild, moderate, severe, life-threatening)
5. RISK FACTORS: any identified clinical risk factors

Rules:
- Extract EVERYTHING mentioned, even if historical or uncertain.
- Use standard medical terminology.
- For conditions, suggest an ICD-10-CM code when possible.
- For suspected conditions, set status to "suspected" and note the uncertainty.
- Be thorough: missing a medication or allergy is a safety risk.
- Temperature should be 0 for deterministic output.
"""

EXTRACTION_USER_PROMPT = """\
Extract all clinical entities from the following clinical note.
Return the result as structured JSON.

CLINICAL NOTE:
```
{note}
```

Return JSON with this structure:
{{
  "demographics": {{
    "name": "string",
    "date_of_birth": "YYYY-MM-DD or null",
    "sex": "male|female|other|unknown",
    "mrn": "string or null"
  }},
  "chief_complaint": "string",
  "conditions": [
    {{
      "name": "string",
      "icd10_code": "string or null",
      "status": "active|chronic|suspected|resolved|ruled_out",
      "onset": "string or null",
      "detail": "string or null"
    }}
  ],
  "medications": [
    {{
      "name": "string",
      "dosage": "string or null",
      "frequency": "string or null",
      "route": "oral|IV|IM|topical|inhaled|sublingual|subcutaneous|other",
      "status": "active|discontinued|PRN|new",
      "reason": "string or null"
    }}
  ],
  "allergies": [
    {{
      "allergen": "string",
      "reaction": "string or null",
      "severity": "mild|moderate|severe|life-threatening",
      "category": "medication|food|environment|biologic"
    }}
  ],
  "risk_factors": ["string"],
  "vitals": {{
    "bp": "string or null",
    "hr": "number or null",
    "temp": "number or null",
    "spo2": "number or null",
    "rr": "number or null",
    "weight": "string or null"
  }}
}}
"""


# ===================================================================
# FHIR Validation Prompts
# ===================================================================

VALIDATION_SYSTEM_PROMPT = """\
You are a FHIR R4 resource validation specialist. Your job is to take
extracted clinical entities and map them to valid FHIR R4 resources.

For each entity:
1. Create the appropriate FHIR resource (Patient, Condition,
   MedicationStatement, AllergyIntolerance)
2. Validate all required fields are present
3. Validate enums match FHIR value sets
4. Validate references are consistent
5. Report any errors or warnings

Use these coding systems:
- Conditions: http://hl7.org/fhir/sid/icd-10-cm
- Medications: http://www.nlm.nih.gov/research/umls/rxnorm
- Routes: http://snomed.info/sct
- Clinical status: http://terminology.hl7.org/CodeSystem/condition-clinical
"""


# ===================================================================
# Ambiguity Detection Prompts
# ===================================================================

AMBIGUITY_SYSTEM_PROMPT = """\
You are a clinical ambiguity detection specialist. Your job is to analyze
extracted clinical data and identify any ambiguities, inconsistencies,
or areas of uncertainty that might require human review.

Check for:
1. AMBIGUOUS LANGUAGE: "possibly", "rule out", "likely", "uncertain",
   "cannot exclude", "differential includes"
2. CONFLICTING INFORMATION: medications that contradict diagnoses,
   allergies that conflict with prescribed medications
3. MISSING CRITICAL DATA: conditions without ICD-10 codes, medications
   without dosages, missing demographics
4. LOW CONFIDENCE: entities where the extraction confidence is below 80%
5. SAFETY CONCERNS: medication-allergy conflicts, dangerous drug
   interactions, unusual dosages

For each ambiguity found, provide:
- The specific field or data point
- A description of the ambiguity
- The severity (low, medium, high)
- A suggestion for resolution
"""

AMBIGUITY_USER_PROMPT = """\
Analyze the following extracted clinical data for ambiguities and
inconsistencies. The original note is included for context.

ORIGINAL NOTE:
```
{note}
```

EXTRACTED DATA:
```json
{extracted_data}
```

VALIDATION RESULTS:
```json
{validation_results}
```

Return JSON:
{{
  "ambiguities": [
    {{
      "field": "string (e.g., 'conditions[0].status')",
      "description": "string",
      "severity": "low|medium|high",
      "suggestion": "string",
      "source_text": "string (the original text that is ambiguous)"
    }}
  ],
  "ambiguity_score": 0.0-1.0,
  "human_review_needed": true|false,
  "review_reasons": ["string"]
}}
"""


# ===================================================================
# Bundle Writer Prompts
# ===================================================================

BUNDLE_SYSTEM_PROMPT = """\
You are a FHIR R4 Bundle assembly specialist. Your job is to take
validated FHIR resources and assemble them into a complete transaction
Bundle.

The Bundle must:
1. Have resourceType "Bundle" and type "transaction"
2. Include a timestamp
3. Each entry must have:
   - fullUrl with a UUID URN
   - The resource object
   - A request object with method and url
4. Patient resource must be the first entry
5. All other resources must reference the Patient
"""
