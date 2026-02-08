import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import faiss
import tiktoken
from sentence_transformers import SentenceTransformer


RAW_DIR = Path("data/raw")
META_PATH = RAW_DIR / "metadata.jsonl"

INDEX_DIR = Path("index")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS_PARQUET = INDEX_DIR / "chunks.parquet"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"

# --- Chunking config ---
ENCODING_NAME = "cl100k_base"     # solid general tokenizer
CHUNK_TOKENS = 800               # good default for wiki-style text
CHUNK_OVERLAP = 120              # helps continuity across chunks

# --- Embedding config ---
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # local + fast, 384-dim


@dataclass
class Doc:
    title: str
    url: str
    path: str
    fetched_at: str
    source: str
    canon: str = "TVD"
    category: str = ""


def load_metadata() -> List[Doc]:
    if not META_PATH.exists():
        raise FileNotFoundError("data/raw/metadata.jsonl not found. Run ingestion first.")

    docs: List[Doc] = []
    for line in META_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        docs.append(
            Doc(
                title=rec["title"],
                url=rec["url"],
                path=rec["path"],
                fetched_at=rec.get("fetched_at", ""),
                source=rec.get("source", "vampirediaries.fandom.com"),
                canon=rec.get("canon", "TVD"),
                category=rec.get("category", ""),
            )
        )
    return docs


def normalize_text(text: str) -> str:
    # Light cleanup: collapse excessive blank lines, strip weird spacing
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_by_tokens(text: str, encoding, chunk_tokens: int, overlap: int) -> List[str]:
    tokens = encoding.encode(text)
    chunks: List[str] = []

    start = 0
    n = len(tokens)

    while start < n:
        end = min(start + chunk_tokens, n)
        chunk_toks = tokens[start:end]
        chunk_text = encoding.decode(chunk_toks).strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end == n:
            break
        start = max(0, end - overlap)

    return chunks


def build_chunks(docs: List[Doc]) -> pd.DataFrame:
    encoding = tiktoken.get_encoding(ENCODING_NAME)

    rows: List[Dict[str, Any]] = []
    chunk_id = 0

    for doc in docs:
        p = Path(doc.path)
        if not p.exists():
            # If raw files were cleaned/wiped, skip gracefully
            continue

        text = normalize_text(p.read_text(encoding="utf-8", errors="ignore"))
        chunks = chunk_by_tokens(text, encoding, CHUNK_TOKENS, CHUNK_OVERLAP)

        for i, chunk in enumerate(chunks):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "doc_title": doc.title,
                    "url": doc.url,
                    "source": doc.source,
                    "fetched_at": doc.fetched_at,
                    "canon": doc.canon,
                    "category": doc.category,
                    "chunk_index": i,
                    "text": chunk,
                }
            )
            chunk_id += 1

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No chunks were created. Check data/raw files and metadata.jsonl.")
    return df


def embed_texts(texts: List[str], model_name: str) -> np.ndarray:
    model = SentenceTransformer(model_name)
    # normalize_embeddings=True makes cosine similarity easier
    emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")
    return emb


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    # Since we normalized embeddings, cosine similarity == inner product
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def main() -> None:
    docs = load_metadata()
    df = build_chunks(docs)

    # Save chunks table first (useful for debugging even if embedding fails)
    df.to_parquet(CHUNKS_PARQUET, index=False)

    embeddings = embed_texts(df["text"].tolist(), EMBED_MODEL_NAME)
    index = build_faiss_index(embeddings)

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print("\n✅ Index build complete")
    print(f"- Chunks saved: {CHUNKS_PARQUET}  (rows={len(df)})")
    print(f"- FAISS index:  {FAISS_INDEX_PATH}")
    print(f"- Embedding dim: {embeddings.shape[1]}")


if __name__ == "__main__":
    main()
