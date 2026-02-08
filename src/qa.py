# src/qa.py
from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from route import RetrievalHit, decide_route
from retrieve import retrieve_topk

INDEX_DIR = Path("index")
CHUNKS_PATH = INDEX_DIR / "chunks.parquet"
FAISS_PATH = INDEX_DIR / "faiss.index"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
GROQ_MODEL = "llama-3.1-8b-instant"  # Groq's Llama 3.1 8B

# LLM Backend: set LLM_BACKEND=groq or LLM_BACKEND=ollama
# Defaults to Ollama locally, Groq if GROQ_API_KEY is set

def _get_llm_backend() -> str:
    """Determine which LLM backend to use."""
    backend = os.environ.get("LLM_BACKEND", "").lower()
    if backend in ("groq", "ollama"):
        return backend
    # Auto-detect: if GROQ_API_KEY is set, use Groq
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    return "ollama"


def _get_groq_client():
    """Get or create Groq client."""
    try:
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        return Groq(api_key=api_key)
    except ImportError:
        raise ImportError("groq package not installed. Run: pip install groq")

TOP_K_RETRIEVE = 12       # retrieve more candidates for reranking
TOP_K_CONTEXT = 5         # pass top 5 to the LLM
MAX_CHARS_PER_HIT = 1800  # truncate long chunks to reduce noise


# Out-of-scope patterns (actors, production, meta questions)
_OUT_OF_SCOPE_PATTERNS = [
    # actors / casting / real-world
    "who plays", "played by", "portrayed by", "cast of", "actor", "actress",
    # production / BTS / meta
    "budget", "filming location", "filmed in", "shoot location",
    "producer", "produced by", "writers room", "writer of",
    "julie plec", "kevin williamson",
    "ratings", "viewers", "viewership",
    "awards", "emmy", "nomination",
    # transcripts / lyrics
    "full transcript", "transcript of", "lyrics", "theme song",
]


def _is_out_of_scope_canon_only(query: str) -> bool:
    q = query.lower().strip()
    return any(p in q for p in _OUT_OF_SCOPE_PATTERNS)


def load_assets():
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Missing {CHUNKS_PATH}. Run src/chunk_and_index.py first.")
    if not FAISS_PATH.exists():
        raise FileNotFoundError(f"Missing {FAISS_PATH}. Run src/chunk_and_index.py first.")

    df = pd.read_parquet(CHUNKS_PATH)
    index = faiss.read_index(str(FAISS_PATH))
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return df, index, embedder


def embed_query(embedder: SentenceTransformer, query: str) -> np.ndarray:
    vec = embedder.encode([query], normalize_embeddings=True)
    return np.asarray(vec, dtype="float32")


def retrieve(df: pd.DataFrame, index: faiss.Index, qvec: np.ndarray, top_k: int) -> List[RetrievalHit]:
    scores, ids = index.search(qvec, top_k)
    hits: List[RetrievalHit] = []
    for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
        rec = df.iloc[int(idx)]
        hits.append(
            RetrievalHit(
                score=float(score),
                title=str(rec["doc_title"]),
                url=str(rec["url"]),
                text=str(rec["text"]),
            )
        )
    return hits


def build_prompt(query: str, hits: List[RetrievalHit], comprehensive: bool = False) -> str:
    # Use more context for comprehensive answers
    context_limit = TOP_K_CONTEXT + 3 if comprehensive else TOP_K_CONTEXT
    
    context_blocks = []
    for i, h in enumerate(hits[:context_limit], start=1):
        txt = h.text.strip()
        if len(txt) > MAX_CHARS_PER_HIT:
            txt = txt[:MAX_CHARS_PER_HIT] + "\n...[truncated]..."
        block = f"[{i}] title={h.title}\nurl={h.url}\ntext:\n{txt}\n"
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    if comprehensive:
        return f"""The user asked a question that could have multiple answers across different events, seasons, or contexts.
Provide a COMPREHENSIVE answer covering ALL relevant instances found in the context.

Rules:
- Cover ALL different instances/events mentioned in the context (e.g., if something happened multiple times, list each time).
- Organize by event, season, or character if there are multiple instances.
- Use citations like [1] [2] for each claim.
- If there's only one instance, just answer normally.
- Keep each instance description brief (1-2 sentences).

Question: {query}

Context blocks:
{context}
"""
    else:
        return f"""Answer the user's question using ONLY the context blocks below.

Rules:
- Answer based on what IS in the context, even if it's partial information.
- Do NOT say "I don't know" if there is ANY relevant information in the context.
- If you find related information, share it with citations even if it doesn't fully answer the question.
- Only say "I don't know based on the provided sources." if the context has ZERO relevant information.
- Keep the answer to 2–6 sentences.
- Add citations like [1] [2] for each claim.
- Do NOT start with "I don't know" and then provide information. Either answer OR refuse, not both.

Question: {query}

Context blocks:
{context}
"""


def pretty_wrap(s: str, width: int = 95) -> str:
    return "\n".join(textwrap.wrap(s, width=width))


# System prompt for the LLM
_SYSTEM_PROMPT = (
    "You are a careful canon-only QA assistant for The Vampire Diaries universe. "
    "You must be faithful to the provided context. Never invent facts. "
    "Always cite sources like [1]. If unsure, say you don't know."
)


def call_llm(prompt: str) -> str:
    """Call the LLM using the configured backend (Ollama or Groq)."""
    backend = _get_llm_backend()
    
    if backend == "groq":
        return _call_groq(prompt)
    else:
        return _call_ollama(prompt)


def _call_ollama(prompt: str) -> str:
    """Call Ollama for local inference."""
    from ollama import chat
    resp = chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return resp["message"]["content"].strip()


def _call_groq(prompt: str) -> str:
    """Call Groq API for cloud inference."""
    client = _get_groq_client()
    
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,  # Lower temperature for more consistent answers
        max_tokens=1024,  # Limit response length for cost control
    )
    
    return response.choices[0].message.content.strip()


def main() -> None:
    df, index, embedder = load_assets()
    print("✅ QA ready. Empty input quits.\n")

    while True:
        q = input("Q> ").strip()
        if not q:
            break

        # Canon-only scope check
        if _is_out_of_scope_canon_only(q):
            print("\nI don't know based on the provided sources.")
            print("Reason: Out of scope for canon-only assistant (production/actors/other series/transcripts).")
            print("\n")
            continue

        hits = retrieve(df, index, embed_query(embedder, q), TOP_K_RETRIEVE)
        decision = decide_route(q, hits)

        print(f"\nRoute: {decision.route}  confidence={decision.confidence:.2f}")
        print(f"Reason: {decision.reason}")

        if decision.route == "CLARIFY":
            print("\nClarifying question:")
            print("Can you specify which character, episode/season, or which exact event you mean?")
            print("\nTop evidence (debug):")
            for i, h in enumerate(hits[:3], start=1):
                print(f"- [{i}] {h.title} (score={h.score:.3f}) {h.url}")
            print("\n")
            continue

        if decision.route == "DONT_KNOW":
            print("\nI don't know based on the sources I have indexed. (Try adding more canon pages.)")
            print("\nTop evidence (debug):")
            for i, h in enumerate(hits[:3], start=1):
                print(f"- [{i}] {h.title} (score={h.score:.3f}) {h.url}")
            print("\n")
            continue

        # ANSWER route
        prompt = build_prompt(q, hits)
        answer = call_llm(prompt)

        # Lightweight guardrail: must cite at least one context block
        if "[" not in answer or "]" not in answer:
            answer = "I don't know based on the provided sources."

        print("\nAnswer:")
        print(pretty_wrap(answer))

        print("\nSources (top retrieved):")
        for i, h in enumerate(hits[:3], start=1):
            print(f"[{i}] {h.title} — {h.url}")
        print("\n")


# Cached assets for programmatic use (eval.py, app.py)
_CACHED_QA_ASSETS = None


def _get_qa_assets():
    """Lazily load and cache assets for reuse."""
    global _CACHED_QA_ASSETS
    if _CACHED_QA_ASSETS is None:
        _CACHED_QA_ASSETS = load_assets()
    return _CACHED_QA_ASSETS


def answer_question(question: str, k: int = 8, canon: str = "TVD", comprehensive: bool = False) -> dict:
    """
    Answer a question using the full RAG pipeline (retrieval + LLM).

    Note: This function does NOT check the router. The caller (e.g., eval.py)
    should check route_question() first and only call this if route == "ANSWER".

    Args:
        question: The user's question
        k: Number of chunks to retrieve
        canon: Which canon to search (TVD, TO, LEG, or ALL for cross-universe)
        comprehensive: If True, provide a comprehensive answer covering all instances

    Canon-only safety net:
    - If the question is out-of-scope (actors/production/transcripts),
      return an "I don't know..." refusal immediately.
    """
    if _is_out_of_scope_canon_only(question):
        return {
            "answer": "I don't know based on the provided sources.",
            "sources": [],
            "hits": [],
        }

    # Use retrieve_topk which properly handles canon filtering
    # Retrieve more for cross-universe or comprehensive queries
    retrieve_k = TOP_K_RETRIEVE + 4 if (canon == "ALL" or comprehensive) else TOP_K_RETRIEVE
    raw_hits = retrieve_topk(question, k=retrieve_k, canon=canon)
    
    # Convert dict hits to RetrievalHit objects for build_prompt
    hits: List[RetrievalHit] = []
    for h in raw_hits:
        hits.append(
            RetrievalHit(
                score=float(h.get("score", 0.0)),
                title=str(h.get("doc_title", h.get("title", ""))),
                url=str(h.get("url", "")),
                text=str(h.get("text", "")),
            )
        )

    prompt = build_prompt(question, hits, comprehensive=comprehensive)
    answer = call_llm(prompt)

    # Must cite at least one context block
    if "[" not in answer or "]" not in answer:
        answer = "I don't know based on the provided sources."

    # Use more sources for comprehensive answers
    source_limit = TOP_K_CONTEXT + 3 if comprehensive else TOP_K_CONTEXT
    sources = []
    for i, h in enumerate(hits[:source_limit], start=1):
        sources.append(
            {
                "url": h.url,
                "title": h.title,
                "rank": i,
            }
        )

    return {
        "answer": answer,
        "sources": sources,
        "hits": hits,
    }


if __name__ == "__main__":
    main()
