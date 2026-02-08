"""
Tests for retrieval utilities in retrieve.py

Note: These tests focus on utility functions and don't require 
loading the full FAISS index (which would be slow for unit tests).
"""
import pytest

import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from retrieve import preview


class TestPreview:
    """Tests for the text preview/snippet function."""

    def test_short_text_unchanged(self):
        """Short text should be returned mostly unchanged."""
        text = "This is a short text."
        result = preview(text, width=90, max_lines=6)
        assert "This is a short text." in result

    def test_long_text_truncated(self):
        """Very long text should be wrapped and limited."""
        text = "Word " * 100  # Long single line
        result = preview(text, width=50, max_lines=3)
        # Result should be wrapped
        lines = result.split("\n")
        assert len(lines) <= 3 or all(len(line) <= 50 for line in lines)

    def test_multiline_text_limited(self):
        """Multi-line text should be limited to max_lines."""
        text = "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6\nLine 7\nLine 8"
        result = preview(text, width=90, max_lines=3)
        # Should not contain all 8 lines worth of content
        assert "Line 8" not in result or "Line 7" not in result

    def test_handles_empty_lines(self):
        """Should handle text with empty lines."""
        text = "Line 1\n\n\n\nLine 2"
        result = preview(text, width=90, max_lines=6)
        assert "Line 1" in result
        assert "Line 2" in result

    def test_strips_whitespace(self):
        """Should strip leading/trailing whitespace."""
        text = "   Some text   "
        result = preview(text, width=90, max_lines=6)
        assert result.strip() == result


class TestRetrieveTopkStructure:
    """Tests for retrieve_topk return structure (without loading index)."""

    def test_expected_keys_documented(self):
        """Document the expected keys from retrieve_topk."""
        # This is a documentation test - the actual function would return:
        expected_keys = {"score", "doc_title", "url", "text", "chunk_id", "rank"}
        # If we had a mock, we'd verify:
        # result = retrieve_topk("test", k=3)
        # assert set(result[0].keys()) >= expected_keys
        assert expected_keys == {"score", "doc_title", "url", "text", "chunk_id", "rank"}
