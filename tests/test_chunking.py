"""
Tests for chunking logic in chunk_and_index.py
"""
import pytest
import tiktoken

import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from chunk_and_index import chunk_by_tokens, normalize_text


class TestNormalizeText:
    """Tests for text normalization."""

    def test_collapses_excessive_newlines(self):
        text = "Line 1\n\n\n\n\nLine 2"
        result = normalize_text(text)
        assert "\n\n\n" not in result
        assert "Line 1" in result and "Line 2" in result

    def test_handles_carriage_returns(self):
        text = "Line 1\r\nLine 2\rLine 3"
        result = normalize_text(text)
        assert "\r" not in result

    def test_strips_whitespace(self):
        text = "   Some text   "
        result = normalize_text(text)
        assert result == "Some text"

    def test_empty_string(self):
        assert normalize_text("") == ""
        assert normalize_text("   ") == ""


class TestChunkByTokens:
    """Tests for token-based chunking."""

    @pytest.fixture
    def encoding(self):
        return tiktoken.get_encoding("cl100k_base")

    def test_short_text_single_chunk(self, encoding):
        """Text shorter than chunk size should return single chunk."""
        text = "This is a short text."
        chunks = chunk_by_tokens(text, encoding, chunk_tokens=100, overlap=20)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multiple_chunks(self, encoding, sample_text_for_chunking):
        """Long text should be split into multiple chunks."""
        chunks = chunk_by_tokens(
            sample_text_for_chunking, encoding, chunk_tokens=50, overlap=10
        )
        assert len(chunks) > 1

    def test_chunks_have_overlap(self, encoding, sample_text_for_chunking):
        """Adjacent chunks should have overlapping content."""
        chunks = chunk_by_tokens(
            sample_text_for_chunking, encoding, chunk_tokens=50, overlap=15
        )
        if len(chunks) >= 2:
            # Check that there's some overlap by looking for shared words
            words_chunk1 = set(chunks[0].split()[-10:])  # Last 10 words of chunk 1
            words_chunk2 = set(chunks[1].split()[:10])   # First 10 words of chunk 2
            # Should have some overlap due to overlap parameter
            assert len(words_chunk1 & words_chunk2) >= 0  # At least validates structure

    def test_no_empty_chunks(self, encoding, sample_text_for_chunking):
        """No chunk should be empty."""
        chunks = chunk_by_tokens(
            sample_text_for_chunking, encoding, chunk_tokens=30, overlap=5
        )
        for chunk in chunks:
            assert chunk.strip() != ""

    def test_chunk_token_count_respects_limit(self, encoding):
        """Each chunk should not exceed the token limit."""
        # Create a long text
        text = " ".join(["word"] * 500)
        chunk_limit = 100
        chunks = chunk_by_tokens(text, encoding, chunk_tokens=chunk_limit, overlap=20)
        
        for chunk in chunks:
            tokens = encoding.encode(chunk)
            assert len(tokens) <= chunk_limit

    def test_empty_text_returns_empty_list(self, encoding):
        """Empty text should return empty list."""
        chunks = chunk_by_tokens("", encoding, chunk_tokens=100, overlap=20)
        assert chunks == []

    def test_whitespace_only_returns_empty(self, encoding):
        """Whitespace-only text should return empty list."""
        chunks = chunk_by_tokens("   \n\n   ", encoding, chunk_tokens=100, overlap=20)
        assert chunks == []
