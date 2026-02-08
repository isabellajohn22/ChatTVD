# Changelog

## v2.0.0 — Multi-Universe Support

Expanded from TVD-only to full Vampire Diaries Universe support.

### Features
- **Multi-canon support**: Added The Originals and Legacies alongside TVD
- **Structured URL management**: `data/sources.yaml` organizes pages by canon and category
- **Canon filtering**: Retrieval filters by selected universe
- **Chat UI**: Conversational interface with conversation memory
- **Universe selector**: Sidebar toggle between TVD, TO, Legacies, and cross-universe search

### Router Improvements
- Out-of-scope detection for actors, production, and subjective questions
- Two-tier ambiguity detection (strong markers + semantic confirmation)
- Tuned thresholds for 98.9% route accuracy

### Evaluation
- Expanded to 90 questions across all three shows
- Per-canon metrics breakdown
- Versioned runs under `eval/runs/`

### Testing
- Added 50 pytest unit tests for chunking, routing, and evaluation

---

## v1.0.0 — Initial Release

Basic TVD-only RAG system with three-way routing.

### Features
- MediaWiki ingestion from Fandom
- Token-based chunking with FAISS indexing
- ANSWER / CLARIFY / DONT_KNOW routing
- Citation-grounded LLM answers
- Streamlit UI

### Evaluation
- Hand-curated eval set
- Route accuracy and false answer rate metrics
- Calibration plots
