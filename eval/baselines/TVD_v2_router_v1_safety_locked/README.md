# TVD RAG — Router v1 (Safety Locked)

This baseline represents a conservative, citation-safe RAG configuration
for The Vampire Diaries universe.

## Configuration
- Canon scope: TVD only
- Router strategy: Precision-first (no hallucinated answers)
- Citations: Required for all ANSWER outputs
- Ambiguous questions: Routed to CLARIFY
- Out-of-scope questions: Routed to DONT_KNOW

## Evaluation Summary
- False answer rate: 0.0%
- Citation presence: 100%
- Required source hit rate: 100%
- False refusal rate: ~47%

## Interpretation
The system intentionally favors safety and correctness over recall.
False refusals are accepted in order to eliminate hallucinated answers.

This snapshot is frozen for comparison against future router and corpus iterations.

