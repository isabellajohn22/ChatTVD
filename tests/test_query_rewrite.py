# tests/test_query_rewrite.py
"""
Unit tests for query normalization and rewriting.
Tests messy user input handling: typos, fragments, slang, missing context.
"""
import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from query_rewrite import (
    normalize_query,
    normalize_whitespace,
    normalize_punctuation,
    fix_typos,
    remove_fillers,
    expand_synonyms,
    detect_entities,
    detect_universe_from_query,
    check_universe_mismatch,
    RewriteResult,
)


# =============================================================================
# Basic Normalization Tests
# =============================================================================

class TestNormalizeWhitespace:
    def test_collapse_multiple_spaces(self):
        assert normalize_whitespace("who   is    elena") == "who is elena"
    
    def test_trim_edges(self):
        assert normalize_whitespace("  hello world  ") == "hello world"
    
    def test_tabs_and_newlines(self):
        assert normalize_whitespace("who\tis\nelena") == "who is elena"


class TestNormalizePunctuation:
    def test_collapse_repeated_question_marks(self):
        assert normalize_punctuation("really???") == "really?"
    
    def test_collapse_repeated_exclamation(self):
        assert normalize_punctuation("wow!!!") == "wow!"
    
    def test_smart_quotes(self):
        # Smart quotes: U+201C and U+201D should become straight quotes
        result = normalize_punctuation("\u201chello\u201d")
        # The result should have straight quotes
        assert result == '"hello"'


class TestFixTypos:
    def test_character_name_typo(self):
        assert "elena" in fix_typos("elana").lower()
    
    def test_damien_to_damon(self):
        assert "damon" in fix_typos("damien").lower()
    
    def test_haley_to_hayley(self):
        assert "hayley" in fix_typos("haley").lower()
    
    def test_claus_to_klaus(self):
        assert "klaus" in fix_typos("claus").lower()
    
    def test_preserve_trailing_punctuation(self):
        result = fix_typos("damien?")
        assert result.endswith("?")
    
    def test_preserve_case(self):
        result = fix_typos("Damien")
        assert result[0].isupper()


class TestRemoveFillers:
    def test_remove_pls(self):
        result = remove_fillers("pls tell me about elena")
        assert "pls" not in result.lower()
    
    def test_remove_like(self):
        result = remove_fillers("who is like bonnie")
        assert "like" not in result.lower()
    
    def test_remove_umm(self):
        result = remove_fillers("umm who is stefan")
        assert "umm" not in result.lower()
    
    def test_preserve_meaning(self):
        result = remove_fillers("pls tell me about elena idk")
        assert "elena" in result.lower()


class TestExpandSynonyms:
    def test_dad_to_father(self):
        result = expand_synonyms("who is klaus dad")
        assert "father" in result.lower()
    
    def test_ring_to_daylight_ring(self):
        result = expand_synonyms("what is the ring")
        assert "daylight ring" in result.lower()
    
    def test_cure_expansion(self):
        result = expand_synonyms("why does the cure work")
        assert "Cure" in result


# =============================================================================
# Entity Detection Tests
# =============================================================================

class TestDetectEntities:
    def test_detect_elena(self):
        entities = detect_entities("who is elena")
        aliases = [e[0] for e in entities]
        assert "elena" in aliases
    
    def test_detect_multiple(self):
        entities = detect_entities("damon and stefan")
        aliases = [e[0] for e in entities]
        assert "damon" in aliases
        assert "stefan" in aliases
    
    def test_canonical_name_returned(self):
        entities = detect_entities("who is klaus")
        canonical_names = [e[1] for e in entities]
        assert "Klaus Mikaelson" in canonical_names
    
    def test_universe_returned(self):
        entities = detect_entities("who is hayley")
        universes = [e[2] for e in entities]
        assert "TO" in universes


class TestDetectUniverseFromQuery:
    def test_tvd_query(self):
        assert detect_universe_from_query("who is elena gilbert") == "TVD"
    
    def test_to_query(self):
        assert detect_universe_from_query("who killed hayley") == "TO"
    
    def test_leg_query(self):
        assert detect_universe_from_query("what is malivore") == "LEG"
    
    def test_ambiguous_returns_none(self):
        result = detect_universe_from_query("what is a vampire")
        # Could be any universe, so might return None or a guess
        assert result is None or result in ["TVD", "TO", "LEG"]


class TestCheckUniverseMismatch:
    def test_hayley_in_tvd(self):
        mismatch, suggested = check_universe_mismatch("who killed hayley", "TVD")
        assert mismatch is True
        assert suggested == "TO"
    
    def test_elena_in_tvd(self):
        mismatch, suggested = check_universe_mismatch("who is elena", "TVD")
        assert mismatch is False
    
    def test_malivore_in_tvd(self):
        mismatch, suggested = check_universe_mismatch("what is malivore", "TVD")
        assert mismatch is True
        assert suggested == "LEG"


# =============================================================================
# Full Pipeline Tests (12+ messy examples)
# =============================================================================

class TestNormalizeQueryFullPipeline:
    """Test the complete normalize_query function with messy inputs."""
    
    def test_messy_01_no_punctuation(self):
        """who killed hayley - no punctuation, TO character"""
        result = normalize_query("who killed hayley", "TVD")
        assert "Hayley Marshall" in result.rewritten
        assert result.universe_mismatch is True
        assert result.suggested_universe == "TO"
    
    def test_messy_02_double_question_marks(self):
        """elena vampire?? - repeated punctuation"""
        result = normalize_query("elena vampire??", "TVD")
        assert "?" in result.rewritten
        assert "??" not in result.rewritten
        assert "Elena Gilbert" in result.rewritten
    
    def test_messy_03_slang(self):
        """klaus dad - informal reference"""
        result = normalize_query("klaus dad", "TVD")
        assert "father" in result.rewritten.lower()
        assert "Klaus Mikaelson" in result.rewritten
    
    def test_messy_04_fragment(self):
        """why cure work - minimal fragment"""
        result = normalize_query("why cure work", "TVD")
        assert "Cure" in result.rewritten
    
    def test_messy_05_typo_character(self):
        """who is damien salvator - typos in name"""
        result = normalize_query("who is damien salvator", "TVD")
        assert "damon" in result.normalized.lower()
    
    def test_messy_06_fillers_and_typo(self):
        """pls tell me about bonny like idk who she is - fillers + typo"""
        result = normalize_query("pls tell me about bonny like idk who she is", "TVD")
        assert "pls" not in result.normalized.lower()
        assert "idk" not in result.normalized.lower()
        assert "bonnie" in result.normalized.lower()
    
    def test_messy_07_lore_term_informal(self):
        """what hapened to the ring - typo + informal term"""
        result = normalize_query("what hapened to the ring", "TVD")
        assert "daylight ring" in result.rewritten.lower()
    
    def test_messy_08_finale_question(self):
        """how did stefan die umm in the finale - filler + context"""
        result = normalize_query("how did stefan die umm in the finale", "TVD")
        assert "umm" not in result.normalized.lower()
        assert "Stefan Salvatore" in result.rewritten
    
    def test_messy_09_family_typo(self):
        """who are the michelsons - family name typo"""
        result = normalize_query("who are the michelsons", "TVD")
        assert "mikaelson" in result.normalized.lower()
    
    def test_messy_10_leg_term(self):
        """malivoire monster thing - LEG typo + fragment"""
        result = normalize_query("malivoire monster thing", "TVD")
        assert "malivore" in result.normalized.lower()
        assert result.universe_mismatch is True
    
    def test_messy_11_ship_query(self):
        """caroline and claus - typo in Klaus"""
        result = normalize_query("caroline and claus", "TVD")
        assert "klaus" in result.normalized.lower()
        assert "Caroline Forbes" in result.rewritten
    
    def test_messy_12_tribrid_query(self):
        """when did hope become tribrid - LEG character"""
        result = normalize_query("when did hope become tribrid", "TVD")
        assert "Hope Mikaelson" in result.rewritten
        # Hope is primarily TO but also in LEG
    
    def test_messy_13_all_lowercase_no_spaces(self):
        """whoiselena - edge case (won't fully parse but shouldn't crash)"""
        result = normalize_query("whoiselena", "TVD")
        # Should at least not crash
        assert result.original == "whoiselena"
    
    def test_messy_14_excessive_punctuation(self):
        """omg who is katherine??? like fr - slang + punctuation"""
        result = normalize_query("omg who is katherine??? like fr", "TVD")
        assert "???" not in result.rewritten
        assert "Katherine Pierce" in result.rewritten


class TestRewriteResultStructure:
    """Test that RewriteResult has expected structure."""
    
    def test_result_has_all_fields(self):
        result = normalize_query("who is elena", "TVD")
        assert hasattr(result, "original")
        assert hasattr(result, "normalized")
        assert hasattr(result, "rewritten")
        assert hasattr(result, "detected_entities")
        assert hasattr(result, "detected_universe")
        assert hasattr(result, "suggested_universe")
        assert hasattr(result, "universe_mismatch")
        assert hasattr(result, "hints")
        assert hasattr(result, "suggested_rephrases")
    
    def test_empty_input(self):
        result = normalize_query("", "TVD")
        assert result.normalized == ""
        assert result.rewritten == ""
        assert len(result.hints) > 0


class TestEdgeCases:
    """Edge cases and boundary conditions."""
    
    def test_only_filler_words(self):
        result = normalize_query("pls like umm", "TVD")
        # Should not crash, might return original if all words filtered
        assert result is not None
    
    def test_unicode_characters(self):
        result = normalize_query("who is élena", "TVD")
        assert result is not None
    
    def test_very_long_query(self):
        long_query = "who is " + "elena " * 50
        result = normalize_query(long_query, "TVD")
        assert result is not None
    
    def test_numbers_in_query(self):
        result = normalize_query("what happened in season 3 episode 22", "TVD")
        assert "3" in result.rewritten
        assert "22" in result.rewritten
