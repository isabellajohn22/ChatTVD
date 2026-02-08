"""
Pytest configuration and shared fixtures for TVDU-LoreQa tests.
"""
import sys
from pathlib import Path

import pytest

# Add src to path for imports
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def sample_hits():
    """Sample retrieval hits for testing router logic."""
    return [
        {
            "score": 0.65,
            "doc_title": "Vampire",
            "url": "https://vampirediaries.fandom.com/wiki/Vampire",
            "text": "Vampires are magically reanimated human corpses...",
            "chunk_id": 0,
            "rank": 1,
        },
        {
            "score": 0.55,
            "doc_title": "Original_Vampire",
            "url": "https://vampirediaries.fandom.com/wiki/Original_Vampire",
            "text": "The Original Vampires are the first vampires...",
            "chunk_id": 1,
            "rank": 2,
        },
        {
            "score": 0.45,
            "doc_title": "Hybrid",
            "url": "https://vampirediaries.fandom.com/wiki/Hybrid",
            "text": "A Hybrid is a cross-breed of two species...",
            "chunk_id": 2,
            "rank": 3,
        },
    ]


@pytest.fixture
def weak_hits():
    """Weak retrieval hits that should trigger DONT_KNOW."""
    return [
        {
            "score": 0.25,
            "doc_title": "Mystic_Falls",
            "url": "https://vampirediaries.fandom.com/wiki/Mystic_Falls",
            "text": "Mystic Falls is a fictional town...",
            "chunk_id": 0,
            "rank": 1,
        },
        {
            "score": 0.20,
            "doc_title": "The_Vampire_Diaries",
            "url": "https://vampirediaries.fandom.com/wiki/The_Vampire_Diaries",
            "text": "The Vampire Diaries is an American...",
            "chunk_id": 1,
            "rank": 2,
        },
    ]


@pytest.fixture
def sample_text_for_chunking():
    """Sample text for testing chunking logic."""
    return """The Vampire Diaries Universe
is an American media franchise consisting of several shared, interconnected television series.

The series follows the life of Elena Gilbert, a teenage girl who has just lost both parents 
in a car accident, as she falls in love with a 162-year-old vampire named Stefan Salvatore.

Their relationship becomes increasingly complicated as Stefan's mysterious older brother, 
Damon returns, with a plan to bring back their past love Katherine Pierce.

Klaus Mikaelson is the original hybrid - half vampire, half werewolf. He was born to 
Esther and Mikael in the 10th century.

The cure for vampirism is a mystical elixir that can turn a vampire back into a human.
It was created by Qetsiyah over 2,000 years ago."""
