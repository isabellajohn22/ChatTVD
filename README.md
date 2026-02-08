# TVDU-LoreQA

A retrieval-augmented QA system for The Vampire Diaries universe. Answers canon questions with citations, refuses out-of-scope queries, and asks for clarification on ambiguous questions.

## Features

- **Citation-grounded answers** — Every claim cites a wiki source
- **Controlled failure modes** — Won't hallucinate; refuses or clarifies instead
- **Multi-universe support** — TVD, The Originals, Legacies
- **Local or cloud LLM** — Runs on Ollama (llama3.1:8b) or Groq API

## Quick Start

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.1:8b

# Build index
python src/ingest_fandom.py --all
python src/chunk_and_index.py

# Run
streamlit run app.py
```

## How It Works

```
Question → Retrieve (FAISS) → Route (ANSWER/CLARIFY/DONT_KNOW) → Generate with citations
```

The router decides based on:
- Retrieval score strength
- Query ambiguity detection
- Out-of-scope filtering (actors, production, subjective questions)

Questions route to one of three paths:
- **ANSWER** — Strong evidence found, generate response with citations
- **CLARIFY** — Ambiguous question, ask for specifics
- **DONT_KNOW** — Weak evidence or out-of-scope, refuse gracefully

## Example Queries

| Route | Question | Response |
|-------|----------|----------|
| ANSWER | "What is Vervain?" | "Vervain is an herb that weakens vampires and prevents compulsion... [1]" |
| CLARIFY | "Who used the Ascendant?" | "I need more detail — which Prison World storyline?" |
| DONT_KNOW | "Who plays Sybil?" | "I don't know — actor info is outside the canon corpus." |

## Tech Stack

| Component | Technology |
|-----------|------------|
| Embedding | all-MiniLM-L6-v2 (sentence-transformers) |
| Vector Store | FAISS (IndexFlatIP) |
| LLM | Ollama (local) or Groq (cloud) |
| UI | Streamlit |
| Data Source | Fandom Wiki (MediaWiki API) |

## Project Structure

```
src/
├── ingest_fandom.py    # Fetch wiki pages via MediaWiki API
├── chunk_and_index.py  # Token-based chunking + FAISS indexing
├── retrieve.py         # Vector search with title boosting
├── route.py            # Three-way routing logic
├── query_rewrite.py    # Typo correction, entity detection
├── qa.py               # LLM prompting with citation enforcement
└── eval.py             # Evaluation pipeline with metrics
```

## Evaluation

90 hand-labeled questions across TVD, The Originals, and Legacies.

**Metrics tracked:**
- Route accuracy
- False answer rate (answering when should refuse)
- False refusal rate (refusing when should answer)
- Citation presence rate

Runs are versioned under `eval/runs/`. See `eval/baselines/` for frozen comparisons.

## Design Decisions

**Why three routes instead of binary?**
CLARIFY handles genuine ambiguity (e.g., "Who killed Elena?" has multiple valid answers across seasons) without refusing. This reduces false refusals.

**Why local embeddings?**
MiniLM-L6-v2 is fast, free, and sufficient for this corpus size. No API costs or privacy concerns.

**Why citation enforcement?**
The LLM must include bracket citations or the answer is rejected. Prevents confident-sounding hallucinations.

## Limitations

- Corpus limited to indexed wiki pages
- No multi-turn context
- Entity dictionaries are manually curated

## License

MIT
