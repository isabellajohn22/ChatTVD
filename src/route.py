# src/route.py
"""
Query router for TVDU-LoreQa.

Routes queries to ANSWER, CLARIFY, or DONT_KNOW based on:
1. Out-of-scope detection (actors, production, subjective questions)
2. Retrieval evidence strength
3. Semantic ambiguity detection
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, List, Optional
import numpy as np

Route = Literal["ANSWER", "CLARIFY", "DONT_KNOW"]

# Routing thresholds (tuned on eval set, see eval/baselines/ for calibration)
VERY_WEAK_THRESHOLD = 0.38    # Below this: always DONT_KNOW
MEDIUM_THRESHOLD = 0.45       # Below this with ambiguity: CLARIFY
GOOD_THRESHOLD = 0.52         # Above this: likely ANSWER
STRONG_THRESHOLD = 0.75       # Above this: ANSWER even if ambiguous
SEMANTIC_AMBIGUITY_THRESHOLD = 0.55  # Similarity to ambiguous exemplars


@dataclass
class RetrievalHit:
    score: float
    title: str
    url: str
    text: str


@dataclass
class RouteDecision:
    route: Route
    confidence: float
    reason: str


# Out-of-scope patterns (actors, production, subjective questions)
_OUT_OF_SCOPE_PATTERNS = [
    # Actors / casting / real-world
    "who plays", "played by", "portrayed by", "actor", "actress",
    "real name", "real life",
    # Production / BTS / meta
    "budget", "filming", "filmed", "shoot location",
    "producer", "produced by", "written by", "directed by", "who directed",
    "julie plec", "kevin williamson", "showrunner",
    "ratings", "viewers", "viewership",
    "awards", "emmy", "nomination", "won",
    "cancelled", "renewed", "season 5", "season 6",  # for LEG
    "pilot episode",
    # Transcripts / lyrics / external
    "full transcript", "transcript of", "lyrics", "theme song", "soundtrack",
    # Subjective / opinion / comparison
    "best character", "worst character", "favorite", "should i watch",
    "is it worth", "ranking",
    "the best", "the worst", "the strongest", "the weakest", "the most powerful",
    "who is the best", "what is the best", "what is the strongest",
    # Finale / ending details (often not fully covered in wiki summaries)
    "at the end of", "in the finale", "series finale", "how does it end",
    "how did it end", "ending of",
]

# Strong ambiguity markers: these are almost always ambiguous, no semantic check needed
_STRONG_AMBIGUOUS_MARKERS = [
    "who killed", "who turned", "who died", "who saved", "who used",
    "what happened to", "what happened when",
    "what monsters", "what creatures", "what spells",  # list-type questions
]

# Weaker ambiguity markers: need semantic confirmation
_AMBIGUOUS_MARKERS = [
    "when did", "when was", "when does",
    "which episode", "which season", "which time",
    "how did", "why did",
    "first time", "came back", "returned",
    "true love", "end up with",
]

# Semantic exemplars for ambiguity detection (embedded at runtime)
_AMBIGUOUS_EXEMPLARS = [
    "Who killed the character?",
    "When did they return from the dead?",
    "What happened to the magical object?",
    "Who turned the vampire?",
    "Which time did they die?",
    "How did the character come back?",
    "Who was responsible for the death?",
    "What spell was used?",
]

# Cached embeddings for exemplars
_EXEMPLAR_EMBEDDINGS: Optional[np.ndarray] = None
_EMBEDDING_MODEL = None


def _get_embedding_model():
    """Lazy load the embedding model."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDING_MODEL


def _get_exemplar_embeddings() -> np.ndarray:
    """Get or compute exemplar embeddings."""
    global _EXEMPLAR_EMBEDDINGS
    if _EXEMPLAR_EMBEDDINGS is None:
        model = _get_embedding_model()
        _EXEMPLAR_EMBEDDINGS = model.encode(
            _AMBIGUOUS_EXEMPLARS, 
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    return _EXEMPLAR_EMBEDDINGS


def _semantic_ambiguity_score(query: str) -> float:
    """
    Compute semantic similarity to known ambiguous question patterns.
    Returns max similarity score (0-1).
    """
    try:
        model = _get_embedding_model()
        query_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        exemplar_embs = _get_exemplar_embeddings()
        similarities = query_emb @ exemplar_embs.T
        return float(similarities.max())
    except Exception:
        return 0.0


def _is_out_of_scope(query: str) -> bool:
    """Check if query is about production/actors/subjective topics."""
    q = query.lower().strip()
    return any(p in q for p in _OUT_OF_SCOPE_PATTERNS)


def _is_strongly_ambiguous(query: str) -> bool:
    """Check if query contains strong ambiguity markers (no semantic check needed)."""
    q = query.lower().strip()
    return any(m in q for m in _STRONG_AMBIGUOUS_MARKERS)


def _is_keyword_ambiguous(query: str) -> bool:
    """Check if query contains weaker ambiguity markers (needs semantic confirmation)."""
    q = query.lower().strip()
    return any(m in q for m in _AMBIGUOUS_MARKERS)


def _is_definitional(query: str) -> bool:
    """
    Check if query is asking for a definition (usually safe to answer).
    E.g., "What is X?", "Who is Y?", "What are Z?"
    """
    q = query.lower().strip()
    definitional_patterns = [
        "what is a ", "what is an ", "what is the ",
        "what are ", "who is ", "who are ",
        "define ", "explain ", "describe ",
    ]
    return any(q.startswith(p) for p in definitional_patterns)


def _compute_ambiguity_score(query: str) -> tuple[bool, float, str]:
    """
    Compute overall ambiguity assessment.
    
    Returns:
        (is_ambiguous, score, reason)
    """
    # Definitional questions are NOT ambiguous
    if _is_definitional(query):
        return False, 0.0, "definitional"
    
    # Strong markers are always ambiguous (no semantic check needed)
    if _is_strongly_ambiguous(query):
        return True, 0.80, "strong_keyword"
    
    # Weaker markers need semantic confirmation
    if _is_keyword_ambiguous(query):
        semantic_score = _semantic_ambiguity_score(query)
        if semantic_score >= SEMANTIC_AMBIGUITY_THRESHOLD:
            return True, semantic_score, "keyword+semantic"
    
    return False, 0.0, "none"


def decide_route(query: str, hits: List[RetrievalHit]) -> RouteDecision:
    """
    Route a query based on multiple signals.
    
    Philosophy: Default to ANSWER when we have decent evidence.
    Only CLARIFY when query is truly ambiguous AND evidence isn't strong.
    Only DONT_KNOW when evidence is weak OR query is out-of-scope.
    
    Tuned for high ANSWER recall while catching true edge cases.
    """
    qlow = query.lower().strip()

    # 0) Out-of-scope filter (actors, production, subjective)
    if _is_out_of_scope(qlow):
        return RouteDecision(
            "DONT_KNOW",
            0.92,
            "Out of scope (production/actors/subjective).",
        )

    # 1) No retrieval evidence
    if not hits:
        return RouteDecision("DONT_KNOW", 0.0, "No retrieved evidence.")

    # Extract retrieval stats
    top = float(hits[0].score)
    second = float(hits[1].score) if len(hits) > 1 else 0.0
    margin = top - second

    # 2) Very weak evidence -> DONT_KNOW
    if top < VERY_WEAK_THRESHOLD:
        return RouteDecision("DONT_KNOW", 0.20, f"Very weak retrieval (top={top:.3f}).")

    # 3) Compute ambiguity (only matters for medium evidence)
    is_ambiguous, amb_score, amb_reason = _compute_ambiguity_score(query)

    # 4) Strong evidence -> usually ANSWER, but check for strong ambiguity
    if top >= GOOD_THRESHOLD:
        # Very strong evidence -> ANSWER even if ambiguous
        if top >= STRONG_THRESHOLD:
            conf = min(0.92, 0.70 + (top - STRONG_THRESHOLD) * 0.7)
            return RouteDecision(
                "ANSWER",
                conf,
                f"Strong retrieval (top={top:.3f}).",
            )
        # Good evidence but ambiguous -> CLARIFY
        if is_ambiguous:
            return RouteDecision(
                "CLARIFY",
                0.60,
                f"Good retrieval but ambiguous query (top={top:.3f}, {amb_reason}).",
            )
        # Good evidence, not ambiguous -> ANSWER
        conf = min(0.82, 0.60 + (top - GOOD_THRESHOLD) * 0.6)
        return RouteDecision(
            "ANSWER",
            conf,
            f"Good retrieval (top={top:.3f}).",
        )

    # 5) Medium evidence with ambiguity -> CLARIFY
    if top >= MEDIUM_THRESHOLD:
        if is_ambiguous:
            return RouteDecision(
                "CLARIFY",
                0.55,
                f"Medium evidence + ambiguous query (top={top:.3f}).",
            )
        # Medium evidence, not ambiguous -> cautious ANSWER
        conf = min(0.70, 0.50 + (top - MEDIUM_THRESHOLD) * 1.0)
        return RouteDecision(
            "ANSWER",
            conf,
            f"Moderate retrieval (top={top:.3f}).",
        )

    # 6) Weak evidence (0.38-0.45) -> DONT_KNOW or CLARIFY
    if is_ambiguous:
        return RouteDecision(
            "CLARIFY",
            0.40,
            f"Weak evidence + ambiguous (top={top:.3f}).",
        )
    
    return RouteDecision("DONT_KNOW", 0.30, f"Weak retrieval (top={top:.3f}).")


# =====================================================================
# Importable function for programmatic use (e.g., eval.py)
# =====================================================================

def route_question(question: str, hits: list[dict]) -> dict:
    """
    Route a question based on retrieval hits.

    Args:
        question: The user query
        hits: List of dicts from retrieve_topk(), each with at least:
              score, doc_title (or title), url, text

    Returns:
        Dict with:
        - route: "ANSWER" | "CLARIFY" | "DONT_KNOW"
        - confidence: float in [0,1]
        - reason: str
    """
    retrieval_hits: List[RetrievalHit] = []
    for h in hits:
        retrieval_hits.append(
            RetrievalHit(
                score=float(h.get("score", 0.0)),
                title=str(h.get("doc_title", h.get("title", ""))),
                url=str(h.get("url", "")),
                text=str(h.get("text", "")),
            )
        )

    decision = decide_route(question, retrieval_hits)

    return {
        "route": decision.route,
        "confidence": decision.confidence,
        "reason": decision.reason,
    }
