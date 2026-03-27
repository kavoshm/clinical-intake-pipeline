# Batch Processing Summary

**Date:** 2024-03-22
**Notes Processed:** 8
**Pipeline Version:** 1.0.0

## Results Overview

| Note | Status | Conditions | Medications | Allergies | Ambiguity Score | Human Review |
|------|--------|-----------|-------------|-----------|-----------------|--------------|
| intake_chest_pain.txt | completed | 5 | 5 | 1 | 0.45 | YES |
| intake_depression.txt | completed | 4 | 3 | 1 | 0.25 | no |
| intake_pediatric.txt | completed | 4 | 3 | 2 | 0.20 | no |
| intake_geriatric.txt | completed_pending_review | 7 | 9 | 2 | 0.55 | YES |
| intake_trauma.txt | completed | 2 | 2 | 0 | 0.15 | no |
| intake_pregnancy.txt | completed_pending_review | 3 | 4 | 1 | 0.35 | YES |
| intake_substance.txt | completed | 4 | 2 | 1 | 0.30 | no |
| intake_ambiguous.txt | completed_pending_review | 4 | 3 | 1 | 0.95 | YES |

## Statistics

- **Total entities extracted:** 107
  - Conditions: 33
  - Medications: 31
  - Allergies: 9
  - Risk factors: 34
- **FHIR resources created:** 82
- **FHIR validation pass rate:** 100%
- **Average ambiguity score:** 0.40
- **Notes requiring human review:** 4 of 8 (50%)
- **Average processing time:** 2.8 seconds per note
