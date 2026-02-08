"""
Tests for evaluation utilities in eval.py
"""
import pytest

import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from eval import count_citations, has_any_citation, check_required_sources, compute_metrics


class TestCitationCounting:
    """Tests for citation detection and counting."""

    def test_count_single_citation(self):
        text = "Vampires can be killed with a stake [1]."
        assert count_citations(text) == 1

    def test_count_multiple_citations(self):
        text = "Elena [1] fell in love with Stefan [2] but also Damon [3]."
        assert count_citations(text) == 3

    def test_count_no_citations(self):
        text = "This text has no citations at all."
        assert count_citations(text) == 0

    def test_count_repeated_citation(self):
        text = "Vampires [1] drink blood [1] and fear sunlight [1]."
        assert count_citations(text) == 3

    def test_count_double_digit_citations(self):
        text = "Source [10] and source [12] are referenced."
        assert count_citations(text) == 2

    def test_has_any_citation_true(self):
        text = "The cure was created by Qetsiyah [1]."
        assert has_any_citation(text) is True

    def test_has_any_citation_false(self):
        text = "This has no citations."
        assert has_any_citation(text) is False

    def test_brackets_without_numbers_not_counted(self):
        text = "This has [brackets] but not [citations] in the right format."
        assert count_citations(text) == 0


class TestRequiredSourcesCheck:
    """Tests for required_sources_hit logic."""

    def test_no_required_sources_returns_true(self):
        """If no required sources, always return True."""
        assert check_required_sources([], ["http://a.com"], ["http://b.com"]) is True

    def test_required_source_in_hits(self):
        """Should return True if required source is in hits."""
        required = ["https://vampirediaries.fandom.com/wiki/Vampire"]
        hit_urls = ["https://vampirediaries.fandom.com/wiki/Vampire", "https://other.com"]
        source_urls = []
        assert check_required_sources(required, hit_urls, source_urls) is True

    def test_required_source_in_sources(self):
        """Should return True if required source is in source_urls."""
        required = ["https://vampirediaries.fandom.com/wiki/Vampire"]
        hit_urls = []
        source_urls = ["https://vampirediaries.fandom.com/wiki/Vampire"]
        assert check_required_sources(required, hit_urls, source_urls) is True

    def test_required_source_not_found(self):
        """Should return False if required source not in either list."""
        required = ["https://vampirediaries.fandom.com/wiki/Vampire"]
        hit_urls = ["https://other.com"]
        source_urls = ["https://another.com"]
        assert check_required_sources(required, hit_urls, source_urls) is False

    def test_partial_url_match(self):
        """Should match partial URLs (case-insensitive)."""
        required = ["https://vampirediaries.fandom.com/wiki/Vampire"]
        hit_urls = ["https://vampirediaries.fandom.com/wiki/Vampire#History"]
        source_urls = []
        assert check_required_sources(required, hit_urls, source_urls) is True

    def test_case_insensitive_match(self):
        """URL matching should be case-insensitive."""
        required = ["https://vampirediaries.fandom.com/wiki/VAMPIRE"]
        hit_urls = ["https://vampirediaries.fandom.com/wiki/vampire"]
        source_urls = []
        assert check_required_sources(required, hit_urls, source_urls) is True


class TestComputeMetrics:
    """Tests for metrics computation."""

    def test_empty_results(self):
        """Empty results should return empty dict."""
        assert compute_metrics([]) == {}

    def test_perfect_accuracy(self):
        """All correct predictions should give 100% accuracy."""
        results = [
            {"id": "v2_001", "pred_route": "ANSWER", "expected_route": "ANSWER", "has_citations": True, "required_sources_hit": None},
            {"id": "v2_002", "pred_route": "CLARIFY", "expected_route": "CLARIFY", "has_citations": False, "required_sources_hit": None},
            {"id": "v2_003", "pred_route": "DONT_KNOW", "expected_route": "DONT_KNOW", "has_citations": False, "required_sources_hit": None},
        ]
        metrics = compute_metrics(results)
        assert metrics["accuracy"] == 1.0

    def test_zero_accuracy(self):
        """All wrong predictions should give 0% accuracy."""
        results = [
            {"id": "v2_001", "pred_route": "ANSWER", "expected_route": "CLARIFY", "has_citations": False, "required_sources_hit": None},
            {"id": "v2_002", "pred_route": "CLARIFY", "expected_route": "DONT_KNOW", "has_citations": False, "required_sources_hit": None},
            {"id": "v2_003", "pred_route": "DONT_KNOW", "expected_route": "ANSWER", "has_citations": False, "required_sources_hit": None},
        ]
        metrics = compute_metrics(results)
        assert metrics["accuracy"] == 0.0

    def test_false_answer_rate(self):
        """False answer rate: pred ANSWER when expected != ANSWER."""
        results = [
            {"id": "v2_001", "pred_route": "ANSWER", "expected_route": "ANSWER", "has_citations": True, "required_sources_hit": True},
            {"id": "v2_002", "pred_route": "ANSWER", "expected_route": "CLARIFY", "has_citations": False, "required_sources_hit": None},  # False answer
            {"id": "v2_003", "pred_route": "ANSWER", "expected_route": "DONT_KNOW", "has_citations": False, "required_sources_hit": None},  # False answer
            {"id": "v2_004", "pred_route": "CLARIFY", "expected_route": "CLARIFY", "has_citations": False, "required_sources_hit": None},
        ]
        metrics = compute_metrics(results)
        # 2 false answers out of 3 non-ANSWER expected (2 CLARIFY + 1 DONT_KNOW) = 66.7%
        assert abs(metrics["false_answer_rate"] - 2/3) < 0.01

    def test_false_refusal_rate(self):
        """False refusal rate: pred != ANSWER when expected == ANSWER."""
        results = [
            {"id": "v2_001", "pred_route": "ANSWER", "expected_route": "ANSWER", "has_citations": True, "required_sources_hit": True},
            {"id": "v2_002", "pred_route": "CLARIFY", "expected_route": "ANSWER", "has_citations": False, "required_sources_hit": None},  # False refusal
            {"id": "v2_003", "pred_route": "DONT_KNOW", "expected_route": "ANSWER", "has_citations": False, "required_sources_hit": None},  # False refusal
            {"id": "v2_004", "pred_route": "CLARIFY", "expected_route": "CLARIFY", "has_citations": False, "required_sources_hit": None},
        ]
        metrics = compute_metrics(results)
        # 2 false refusals out of 3 ANSWER expected = 66.7%
        assert abs(metrics["false_refusal_rate"] - 2/3) < 0.01

    def test_citation_presence_rate(self):
        """Citation presence rate on predicted ANSWER."""
        results = [
            {"id": "v2_001", "pred_route": "ANSWER", "expected_route": "ANSWER", "has_citations": True, "required_sources_hit": True},
            {"id": "v2_002", "pred_route": "ANSWER", "expected_route": "ANSWER", "has_citations": False, "required_sources_hit": True},
            {"id": "v2_003", "pred_route": "CLARIFY", "expected_route": "CLARIFY", "has_citations": False, "required_sources_hit": None},  # Not counted
        ]
        metrics = compute_metrics(results)
        # 1 out of 2 ANSWER predictions has citations = 50%
        assert metrics["citation_presence_rate"] == 0.5

    def test_class_metrics_structure(self):
        """Class metrics should have precision, recall, f1 for each route."""
        results = [
            {"id": "v2_001", "pred_route": "ANSWER", "expected_route": "ANSWER", "has_citations": True, "required_sources_hit": True},
        ]
        metrics = compute_metrics(results)
        
        for route in ["ANSWER", "CLARIFY", "DONT_KNOW"]:
            assert route in metrics["class_metrics"]
            assert "precision" in metrics["class_metrics"][route]
            assert "recall" in metrics["class_metrics"][route]
            assert "f1" in metrics["class_metrics"][route]
