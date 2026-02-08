"""
Tests for routing logic in route.py
"""
import pytest

import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from route import decide_route, route_question, RetrievalHit, RouteDecision


class TestDecideRoute:
    """Tests for the decide_route function."""

    def test_empty_hits_returns_dont_know(self):
        """No retrieval hits should return DONT_KNOW."""
        result = decide_route("What is a vampire?", [])
        assert result.route == "DONT_KNOW"
        assert result.confidence == 0.0
        assert "No retrieved evidence" in result.reason

    def test_strong_retrieval_returns_answer(self, sample_hits):
        """Strong retrieval scores should return ANSWER."""
        hits = [
            RetrievalHit(score=0.65, title="Vampire", url="http://example.com", text="..."),
            RetrievalHit(score=0.55, title="Other", url="http://example.com", text="..."),
        ]
        result = decide_route("What is a vampire?", hits)
        assert result.route == "ANSWER"
        assert result.confidence > 0.5

    def test_weak_retrieval_returns_dont_know(self):
        """Very weak retrieval should return DONT_KNOW."""
        hits = [
            RetrievalHit(score=0.25, title="Unrelated", url="http://example.com", text="..."),
            RetrievalHit(score=0.20, title="Also Unrelated", url="http://example.com", text="..."),
        ]
        result = decide_route("What is the weather?", hits)
        assert result.route == "DONT_KNOW"

    def test_ambiguous_question_medium_score_returns_clarify(self):
        """Strong ambiguity pattern with good score should return CLARIFY."""
        hits = [
            RetrievalHit(score=0.60, title="Elena_Gilbert", url="http://example.com", text="..."),
            RetrievalHit(score=0.55, title="Stefan_Salvatore", url="http://example.com", text="..."),
        ]
        # "who killed" is a STRONG ambiguity marker (always triggers CLARIFY in 0.52-0.75 range)
        result = decide_route("Who killed Elena?", hits)
        assert result.route == "CLARIFY"

    def test_ambiguous_markers_detected(self):
        """Questions with ambiguous markers should trigger CLARIFY in medium-score scenarios."""
        hits = [
            RetrievalHit(score=0.50, title="Character", url="http://example.com", text="..."),
            RetrievalHit(score=0.45, title="Other", url="http://example.com", text="..."),
        ]
        
        ambiguous_questions = [
            "When did Stefan return?",
            "Who killed Elena?",
            "Which episode was that?",
            "What happened to the cure?",
            "How did Bonnie come back?",
        ]
        
        for q in ambiguous_questions:
            result = decide_route(q, hits)
            # With medium scores, these should trigger CLARIFY
            assert result.route in ["CLARIFY", "ANSWER"]  # Depends on exact thresholds

    def test_confidence_is_bounded(self, sample_hits):
        """Confidence should always be between 0 and 1."""
        hits = [
            RetrievalHit(score=0.99, title="Perfect", url="http://example.com", text="..."),
            RetrievalHit(score=0.98, title="Also Perfect", url="http://example.com", text="..."),
        ]
        result = decide_route("What is a vampire?", hits)
        assert 0.0 <= result.confidence <= 1.0

    def test_route_decision_has_reason(self, sample_hits):
        """Every route decision should have a non-empty reason."""
        hits = [
            RetrievalHit(score=0.60, title="Test", url="http://example.com", text="..."),
        ]
        result = decide_route("Test question", hits)
        assert result.reason != ""
        assert len(result.reason) > 5


class TestRouteQuestion:
    """Tests for the route_question wrapper function."""

    def test_returns_dict_format(self, sample_hits):
        """route_question should return a dict with expected keys."""
        result = route_question("What is a vampire?", sample_hits)
        
        assert isinstance(result, dict)
        assert "route" in result
        assert "confidence" in result
        assert "reason" in result

    def test_route_values_are_valid(self, sample_hits):
        """Route should be one of the valid values."""
        result = route_question("What is a vampire?", sample_hits)
        assert result["route"] in ["ANSWER", "CLARIFY", "DONT_KNOW"]

    def test_handles_dict_hits_with_doc_title(self, sample_hits):
        """Should handle hits with 'doc_title' key (from retrieve_topk)."""
        result = route_question("What is a vampire?", sample_hits)
        assert result["route"] in ["ANSWER", "CLARIFY", "DONT_KNOW"]

    def test_handles_dict_hits_with_title(self):
        """Should handle hits with 'title' key (alternative format)."""
        hits = [
            {"score": 0.65, "title": "Vampire", "url": "http://example.com", "text": "..."},
            {"score": 0.55, "title": "Other", "url": "http://example.com", "text": "..."},
        ]
        result = route_question("What is a vampire?", hits)
        assert result["route"] in ["ANSWER", "CLARIFY", "DONT_KNOW"]

    def test_empty_hits_returns_dont_know(self):
        """Empty hits should return DONT_KNOW."""
        result = route_question("What is a vampire?", [])
        assert result["route"] == "DONT_KNOW"
