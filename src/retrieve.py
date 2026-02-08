from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import List

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path("index")
CHUNKS_PATH = INDEX_DIR / "chunks.parquet"
FAISS_PATH = INDEX_DIR / "faiss.index"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Better default for RAG: increase coverage, keep context small elsewhere
DEFAULT_TOP_K = 12

# -------------------------------
# Simple query rewrite (retrieval-only)
# -------------------------------
_STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "to", "in", "on", "for", "and", "or",
    "who", "when", "where", "why", "how", "did", "does", "do", "are", "was", "were",
    "tell", "me", "about", "explain",
}

_GENERIC_HEADS = {
    "what is", "who is", "where is", "when did", "what happened", "how did", "why did",
}


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _content_tokens(q: str) -> list[str]:
    q = q.lower()
    toks = re.findall(r"[a-z0-9']+", q)
    return [t for t in toks if t not in _STOPWORDS]


def rewrite_query_for_retrieval(question: str) -> str:
    """
    Rewrite very short/generic questions to help retrieval find the right entity page.

    Examples:
      "what is the witch burial ground" -> "The Vampire Diaries witch burial ground"
      "the cure" -> "The Vampire Diaries the cure vampirism"
    """
    q = _normalize_ws(question)
    qlow = q.lower()

    # If already specific / longer, don't touch it
    content = _content_tokens(qlow)

    is_short = len(content) <= 3 or len(qlow.split()) <= 5
    starts_generic = any(qlow.startswith(h) for h in _GENERIC_HEADS)

    if not (is_short or starts_generic):
        return q

    # Heuristic: anchor to TVDU for retrieval; you still enforce canon in router/qa.
    rewritten = f"The Vampire Diaries Universe {q}"

    # Add a tiny hint for some common generic nouns (optional but helps)
    if "cure" in content:
        rewritten += " vampirism"
    if "ring" in content or "amulet" in content:
        rewritten += " lapis lazuli"
    if "spell" in content:
        rewritten += " magic"
    if "burial" in content or "ground" in content:
        rewritten += " witches"

    return _normalize_ws(rewritten)


# -------------------------------
# Title boost rerank
# -------------------------------
def _title_boost(hits: list[dict], question: str) -> list[dict]:
    """
    Boost hits whose doc_title matches most content tokens in the question.
    This helps push exact pages (e.g., Witch_Burial_Ground) above broad pages.
    """
    q_tokens = _content_tokens(question)
    if not q_tokens:
        return hits

    boosted = []
    for h in hits:
        title = str(h.get("doc_title", "")).lower()
        if not title:
            boosted.append(h)
            continue

        # Count how many query tokens appear in the title
        match_count = sum(1 for t in q_tokens if t in title)

        # Require at least 2 matches OR "most" when there are few tokens
        needed = 2 if len(q_tokens) >= 3 else 1
        if match_count >= needed:
            # Small boost so we don't destroy vector ranking
            # (Keep it conservative; you can tune later.)
            bonus = 0.03 + 0.01 * min(match_count, 4)
            h2 = dict(h)
            h2["score"] = float(h2.get("score", 0.0)) + bonus
            boosted.append(h2)
        else:
            boosted.append(h)

    boosted.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)

    # Reassign ranks after rerank
    for i, h in enumerate(boosted, start=1):
        h["rank"] = i

    return boosted


# -------------------------------
# Core retrieval
# -------------------------------
def load_assets() -> tuple[pd.DataFrame, faiss.Index, SentenceTransformer]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Missing {CHUNKS_PATH}. Run src/chunk_and_index.py first.")
    if not FAISS_PATH.exists():
        raise FileNotFoundError(f"Missing {FAISS_PATH}. Run src/chunk_and_index.py first.")

    df = pd.read_parquet(CHUNKS_PATH)
    index = faiss.read_index(str(FAISS_PATH))
    model = SentenceTransformer(EMBED_MODEL_NAME)
    return df, index, model


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    vec = model.encode([query], normalize_embeddings=True)
    return np.asarray(vec, dtype="float32")


def search(df: pd.DataFrame, index: faiss.Index, qvec: np.ndarray, top_k: int) -> pd.DataFrame:
    scores, ids = index.search(qvec, top_k)
    scores = scores[0].tolist()
    ids = ids[0].tolist()

    rows = []
    for rank, (chunk_id, score) in enumerate(zip(ids, scores), start=1):
        rec = df.iloc[int(chunk_id)].to_dict()
        rec["rank"] = rank
        rec["score"] = float(score)
        rows.append(rec)

    return pd.DataFrame(rows)


def preview(text: str, width: int = 90, max_lines: int = 6) -> str:
    lines = text.strip().splitlines()
    lines = [ln.strip() for ln in lines if ln.strip()]
    lines = lines[:max_lines]
    joined = " ".join(lines)
    return "\n".join(textwrap.wrap(joined, width=width))


# =====================================================================
# Importable function for programmatic use (e.g., eval.py)
# =====================================================================

_CACHED_ASSETS = None


def _get_assets():
    """Lazily load and cache assets for reuse."""
    global _CACHED_ASSETS
    if _CACHED_ASSETS is None:
        _CACHED_ASSETS = load_assets()
    return _CACHED_ASSETS


def retrieve_topk(question: str, k: int = DEFAULT_TOP_K, canon: str = "TVD") -> list[dict]:
    """
    Retrieve top-k chunks for a given question.

    Improvements:
    - rewrites short/generic questions for retrieval
    - filters by canon (if present in chunks table)
    - boosts exact-title matches
    """
    df, index, model = _get_assets()

    # 1) Rewrite query for retrieval only
    retrieval_query = rewrite_query_for_retrieval(question)

    # 2) Vector search
    qvec = embed_query(model, retrieval_query)
    results_df = search(df, index, qvec, k)

    # 3) Optional canon filter (assumes chunks.parquet includes 'canon')
    # "ALL" means search across all universes (no filter)
    if canon and canon != "ALL" and "canon" in results_df.columns:
        results_df = results_df[results_df["canon"] == canon]

    # 4) Convert to hits
    hits = []
    for _, row in results_df.iterrows():
        hits.append(
            {
                "score": float(row["score"]),
                "doc_title": str(row["doc_title"]),
                "url": str(row["url"]),
                "text": str(row["text"]),
                "chunk_id": int(row["chunk_id"]),
                "rank": int(row["rank"]),
            }
        )

    # 5) Title-boost rerank (conservative)
    hits = _title_boost(hits, question)

    return hits


def main() -> None:
    df, index, model = load_assets()

    print("Retrieval ready.")
    print("Type a question and press Enter. Empty input quits.\n")

    while True:
        q = input("Q> ").strip()
        if not q:
            break

        out_hits = retrieve_topk(q, k=DEFAULT_TOP_K, canon="TVD")

        print("\n--- Top matches ---")
        for h in out_hits[:5]:
            print(f"\n#{int(h['rank'])}  score={h['score']:.3f}  canon=TVD")
            print(f"title: {h['doc_title']}")
            print(f"url:   {h['url']}")
            print(preview(h["text"]))
        print("\n")


if __name__ == "__main__":
    main()
