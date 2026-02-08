# src/query_rewrite.py
"""
Query normalization and rewriting for TVDU Lore QA.

Handles messy user input: typos, fragments, slang, missing context.
Expands synonyms, detects entities, and suggests universe corrections.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# =============================================================================
# Entity Knowledge Base
# =============================================================================

# Canonical entity names and their aliases
ENTITY_ALIASES: dict[str, tuple[str, str]] = {
    # Format: alias -> (canonical_name, primary_universe)
    # TVD Characters
    "elena": ("Elena Gilbert", "TVD"),
    "damon": ("Damon Salvatore", "TVD"),
    "stefan": ("Stefan Salvatore", "TVD"),
    "bonnie": ("Bonnie Bennett", "TVD"),
    "caroline": ("Caroline Forbes", "TVD"),
    "jeremy": ("Jeremy Gilbert", "TVD"),
    "matt": ("Matt Donovan", "TVD"),
    "tyler": ("Tyler Lockwood", "TVD"),
    "alaric": ("Alaric Saltzman", "TVD"),
    "ric": ("Alaric Saltzman", "TVD"),
    "jenna": ("Jenna Sommers", "TVD"),
    "katherine": ("Katherine Pierce", "TVD"),
    "kai": ("Kai Parker", "TVD"),
    "jo": ("Jo Laughlin", "TVD"),
    "liv": ("Liv Parker", "TVD"),
    "luke": ("Luke Parker", "TVD"),
    "enzo": ("Enzo St. John", "TVD"),
    "lily": ("Lily Salvatore", "TVD"),
    "silas": ("Silas", "TVD"),
    "qetsiyah": ("Qetsiyah", "TVD"),
    "tessa": ("Qetsiyah", "TVD"),
    "amara": ("Amara", "TVD"),
    
    # The Originals Characters
    "klaus": ("Klaus Mikaelson", "TO"),
    "elijah": ("Elijah Mikaelson", "TO"),
    "rebekah": ("Rebekah Mikaelson", "TO"),
    "kol": ("Kol Mikaelson", "TO"),
    "finn": ("Finn Mikaelson", "TO"),
    "freya": ("Freya Mikaelson", "TO"),
    "hayley": ("Hayley Marshall", "TO"),
    "hope": ("Hope Mikaelson", "TO"),
    "marcel": ("Marcel Gerard", "TO"),
    "davina": ("Davina Claire", "TO"),
    "vincent": ("Vincent Griffith", "TO"),
    "cami": ("Camille O'Connell", "TO"),
    "jackson": ("Jackson Kenner", "TO"),
    "esther": ("Esther Mikaelson", "TO"),
    "mikael": ("Mikael", "TO"),
    "dahlia": ("Dahlia", "TO"),
    "lucien": ("Lucien Castle", "TO"),
    "aurora": ("Aurora de Martel", "TO"),
    "tristan": ("Tristan de Martel", "TO"),
    
    # Legacies Characters
    "landon": ("Landon Kirby", "LEG"),
    "josie": ("Josie Saltzman", "LEG"),
    "lizzie": ("Lizzie Saltzman", "LEG"),
    "mg": ("Milton Greasley", "LEG"),
    "kaleb": ("Kaleb Hawkins", "LEG"),
    "rafael": ("Rafael Waithe", "LEG"),
    "penelope": ("Penelope Park", "LEG"),
    "malivore": ("Malivore", "LEG"),
    "necromancer": ("The Necromancer", "LEG"),
    "clarke": ("Ryan Clarke", "LEG"),
    "ted": ("The Necromancer", "LEG"),
    
    # Multi-universe characters (appear in multiple shows)
    "originals": ("The Originals", "TO"),
    "mikaelsons": ("Mikaelson Family", "TO"),
    "salvatores": ("Salvatore Family", "TVD"),
    "bennetts": ("Bennett Family", "TVD"),
}

# Lore term synonyms
LORE_SYNONYMS: dict[str, str] = {
    "dad": "father",
    "mom": "mother",
    "mum": "mother",
    "bro": "brother",
    "sis": "sister",
    "vamp": "vampire",
    "vamps": "vampires",
    "werewolf gene": "werewolf curse",
    "wolf": "werewolf",
    "wolves": "werewolves",
    "turned": "sired",
    "ring": "daylight ring",
    "cure": "the Cure",
    "the cure": "the Cure",
    "other side": "the Other Side",
    "otherside": "the Other Side",
    "prison world": "Prison World",
    "salvatore school": "Salvatore Boarding School",
    "boarding school": "Salvatore Boarding School",
    "merge": "the Merge",
    "gemini": "Gemini Coven",
    "heretic": "Heretics",
    "heretics": "Heretics",
    "siphoner": "Siphoner",
    "siphon": "Siphoner",
    "tribrid": "Tribrid",
    "hybrid": "Hybrid",
    "original vampire": "Original Vampire",
    "originals": "Original Vampires",
    "white oak": "White Oak Stake",
    "dagger": "Silver Daggers",
    "daggers": "Silver Daggers",
    "ancestor": "Ancestral Magic",
    "ancestors": "Ancestral Magic",
    "harvest": "the Harvest",
    "hollow": "the Hollow",
    "phoenix stone": "Phoenix Stone",
    "ascendant": "Ascendant",
    "expression": "Expression",
    "travelers": "Travelers",
    "augustine": "Augustine Society",
    "armory": "the Armory",
    "sirens": "Sirens",
    "cade": "Arcadius",
    "devil": "Arcadius",
    "hell": "Hell",
    "peace": "Peace",
}

# Filler words to remove
FILLER_WORDS = {
    "pls", "plz", "please", "like", "umm", "um", "uh", "uhh",
    "idk", "tbh", "ngl", "lol", "lmao", "btw", "fyi",
    "kinda", "sorta", "basically", "literally", "actually",
    "just", "really", "very", "so", "well",
}

# Common typos and corrections
TYPO_CORRECTIONS: dict[str, str] = {
    # Character names
    "elana": "elena",
    "elaina": "elena",
    "elayna": "elena",
    "damien": "damon",
    "daimon": "damon",
    "stephane": "stefan",
    "stephan": "stefan",
    "bonny": "bonnie",
    "carolyn": "caroline",
    "carolyne": "caroline",
    "catharine": "katherine",
    "katerina": "katherine",
    "cathrine": "katherine",
    "haley": "hayley",
    "hailey": "hayley",
    "halley": "hayley",
    "claus": "klaus",
    "klause": "klaus",
    "elijiah": "elijah",
    "rebeka": "rebekah",
    "rebecca": "rebekah",
    "rebeccah": "rebekah",
    "marsel": "marcel",
    "devina": "davina",
    "davinah": "davina",
    "alarick": "alaric",
    "enso": "enzo",
    "landin": "landon",
    "josee": "josie",
    "josey": "josie",
    "lizzey": "lizzie",
    "lizie": "lizzie",
    
    # Lore terms
    "vampier": "vampire",
    "vampyre": "vampire",
    "wearwolf": "werewolf",
    "wherewolf": "werewolf",
    "warewolf": "werewolf",
    "malivoire": "malivore",
    "malivior": "malivore",
    "malivor": "malivore",
    "origanals": "originals",
    "origianls": "originals",
    "michaelson": "mikaelson",
    "mikaeleson": "mikaelson",
    "mikealson": "mikaelson",
    "michelsons": "mikaelsons",
    "michelson": "mikaelson",
    "salvatorre": "salvatore",
    "bennet": "bennett",
    "syphoner": "siphoner",
    "syphon": "siphon",
    "siphen": "siphon",
    "trybrid": "tribrid",
    "hybred": "hybrid",
    "hibrid": "hybrid",
}

# Universe-specific terms for detection
UNIVERSE_INDICATORS: dict[str, list[str]] = {
    "TVD": [
        "elena", "damon", "stefan", "bonnie", "caroline", "mystic falls",
        "gilbert", "salvatore boarding", "augustine", "heretics", "kai parker",
        "silas", "qetsiyah", "travelers", "prison world", "lily salvatore",
        "gemini coven", "the merge", "armory", "sirens", "cade", "hell",
    ],
    "TO": [
        "hayley", "marcel", "davina", "vincent", "cami", "new orleans",
        "crescent", "harvest", "ancestral", "dahlia", "hollow", "lucien",
        "aurora", "tristan", "strix", "jackson kenner", "francesca",
    ],
    "LEG": [
        "landon", "josie", "lizzie", "malivore", "salvatore school",
        "rafael", "mg", "kaleb", "necromancer", "clarke", "super squad",
        "monster of the week", "triad", "jinni", "sphinx", "tribrid",
    ],
}

# Characters that appear across universes (with their primary)
CROSS_UNIVERSE_CHARACTERS: dict[str, list[str]] = {
    "klaus": ["TVD", "TO"],
    "elijah": ["TVD", "TO"],
    "rebekah": ["TVD", "TO"],
    "kol": ["TVD", "TO"],
    "finn": ["TVD", "TO"],
    "esther": ["TVD", "TO"],
    "mikael": ["TVD", "TO"],
    "hope": ["TO", "LEG"],
    "alaric": ["TVD", "LEG"],
    "caroline": ["TVD", "LEG"],
    "josie": ["TO", "LEG"],
    "lizzie": ["TO", "LEG"],
    "freya": ["TO", "LEG"],
}


# =============================================================================
# Rewrite Result
# =============================================================================

@dataclass
class RewriteResult:
    """Result of query normalization and rewriting."""
    original: str
    normalized: str
    rewritten: str
    detected_entities: list[str] = field(default_factory=list)
    detected_universe: Optional[str] = None
    suggested_universe: Optional[str] = None
    universe_mismatch: bool = False
    hints: list[str] = field(default_factory=list)
    suggested_rephrases: list[str] = field(default_factory=list)


# =============================================================================
# Normalization Functions
# =============================================================================

def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces and trim."""
    return " ".join(text.split())


def normalize_punctuation(text: str) -> str:
    """Collapse repeated punctuation, normalize quotes."""
    # Collapse repeated punctuation
    text = re.sub(r'([?!.]){2,}', r'\1', text)
    # Normalize curly/smart quotes to straight quotes
    text = text.replace('\u201c', '"').replace('\u201d', '"')  # " and "
    text = text.replace('\u2018', "'").replace('\u2019', "'")  # ' and '
    return text


def fix_typos(text: str) -> str:
    """Apply typo corrections while preserving case."""
    words = text.split()
    corrected = []
    for word in words:
        word_lower = word.lower().strip("?.,!;:'\"")
        if word_lower in TYPO_CORRECTIONS:
            correction = TYPO_CORRECTIONS[word_lower]
            # Preserve original case pattern
            if word[0].isupper():
                correction = correction.capitalize()
            # Preserve trailing punctuation
            trailing = ""
            for char in reversed(word):
                if char in "?.,!;:'\"":
                    trailing = char + trailing
                else:
                    break
            corrected.append(correction + trailing)
        else:
            corrected.append(word)
    return " ".join(corrected)


def remove_fillers(text: str) -> str:
    """Remove filler words while preserving sentence structure."""
    words = text.split()
    filtered = []
    for word in words:
        word_lower = word.lower().strip("?.,!;:'\"")
        if word_lower not in FILLER_WORDS:
            filtered.append(word)
    return " ".join(filtered) if filtered else text


def expand_synonyms(text: str) -> str:
    """Expand lore-specific synonyms."""
    result = text
    text_lower = text.lower()
    
    # Sort by length (longest first) to avoid partial matches
    for term, expansion in sorted(LORE_SYNONYMS.items(), key=lambda x: -len(x[0])):
        # Use word boundary matching
        pattern = r'\b' + re.escape(term) + r'\b'
        if re.search(pattern, text_lower, re.IGNORECASE):
            # Replace while preserving some context
            result = re.sub(pattern, expansion, result, flags=re.IGNORECASE)
            text_lower = result.lower()
    
    return result


def detect_entities(text: str) -> list[tuple[str, str, str]]:
    """
    Detect character/entity mentions.
    
    Returns:
        List of (alias, canonical_name, universe) tuples
    """
    text_lower = text.lower()
    detected = []
    
    for alias, (canonical, universe) in ENTITY_ALIASES.items():
        pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, text_lower):
            detected.append((alias, canonical, universe))
    
    return detected


def detect_universe_from_query(text: str) -> Optional[str]:
    """Detect which universe the query is most likely about."""
    text_lower = text.lower()
    scores = {"TVD": 0, "TO": 0, "LEG": 0}
    
    for universe, terms in UNIVERSE_INDICATORS.items():
        for term in terms:
            if term in text_lower:
                scores[universe] += 1
    
    # Also check entity mentions
    entities = detect_entities(text)
    for _, _, universe in entities:
        scores[universe] += 1
    
    # Find max
    max_score = max(scores.values())
    if max_score == 0:
        return None
    
    winners = [u for u, s in scores.items() if s == max_score]
    return winners[0] if len(winners) == 1 else None


def check_universe_mismatch(query: str, selected_universe: str) -> tuple[bool, Optional[str]]:
    """
    Check if query mentions a different universe than selected.
    
    Returns:
        (is_mismatch, suggested_universe)
    """
    # No mismatch possible if searching all universes
    if selected_universe == "ALL":
        return False, None
    
    detected = detect_universe_from_query(query)
    
    if detected is None:
        return False, None
    
    if detected != selected_universe:
        return True, detected
    
    return False, None


def add_entity_hints(text: str, entities: list[tuple[str, str, str]]) -> str:
    """Add canonical entity names to query for better retrieval."""
    if not entities:
        return text
    
    # Collect canonical names not already in text
    hints = []
    text_lower = text.lower()
    for alias, canonical, _ in entities:
        canonical_lower = canonical.lower()
        if canonical_lower not in text_lower and alias != canonical_lower:
            hints.append(canonical)
    
    if hints:
        return f"{text} ({', '.join(hints)})"
    return text


def ensure_question_form(text: str) -> str:
    """Ensure the query ends with proper punctuation."""
    text = text.strip()
    if text and text[-1] not in "?!.":
        # Check if it looks like a question
        question_words = ["who", "what", "when", "where", "why", "how", "which", "is", "are", "was", "were", "did", "does", "can", "could", "would", "should"]
        first_word = text.split()[0].lower() if text else ""
        if first_word in question_words:
            text += "?"
        else:
            text += "."
    return text


def generate_rephrases(text: str, entities: list[tuple[str, str, str]]) -> list[str]:
    """Generate suggested rephrases for failed queries."""
    rephrases = []
    text_lower = text.lower()
    
    # Add canonical entity names
    if entities:
        canonical_names = [canonical for _, canonical, _ in entities]
        rephrases.append(f"Try: \"{text}\" with full name: {', '.join(canonical_names)}")
    
    # Suggest adding context
    if "who" in text_lower or "what" in text_lower:
        rephrases.append(f"Try adding context: \"{text}\" + which season or episode?")
    
    # Suggest being more specific
    if len(text.split()) < 5:
        rephrases.append("Try being more specific about the character or event.")
    
    return rephrases[:3]


# =============================================================================
# Main Rewrite Function
# =============================================================================

def normalize_query(raw: str, selected_universe: str = "TVD") -> RewriteResult:
    """
    Full query normalization and rewriting pipeline.
    
    Args:
        raw: The raw user input
        selected_universe: Currently selected universe (TVD, TO, LEG)
    
    Returns:
        RewriteResult with normalized query, detected entities, and suggestions
    """
    original = raw.strip()
    
    if not original:
        return RewriteResult(
            original=original,
            normalized="",
            rewritten="",
            hints=["Please enter a question about The Vampire Diaries Universe."],
        )
    
    # Step 1: Basic normalization
    text = normalize_whitespace(original)
    text = normalize_punctuation(text)
    
    # Step 2: Fix typos (before entity detection)
    text = fix_typos(text)
    
    # Step 3: Remove fillers
    text = remove_fillers(text)
    
    # Normalized version (for display)
    normalized = text
    
    # Step 4: Detect entities
    entities = detect_entities(text)
    detected_entities = [canonical for _, canonical, _ in entities]
    
    # Step 5: Detect universe from query
    detected_universe = detect_universe_from_query(text)
    
    # Step 6: Check for universe mismatch
    mismatch, suggested_universe = check_universe_mismatch(text, selected_universe)
    
    # Step 7: Expand synonyms
    text = expand_synonyms(text)
    
    # Step 8: Add entity hints for retrieval
    text = add_entity_hints(text, entities)
    
    # Step 9: Ensure proper question form
    text = ensure_question_form(text)
    
    # Rewritten version (for retrieval)
    rewritten = text
    
    # Step 10: Generate hints
    hints = []
    if mismatch and suggested_universe:
        universe_names = {"TVD": "The Vampire Diaries", "TO": "The Originals", "LEG": "Legacies"}
        hints.append(
            f"This question might be about {universe_names.get(suggested_universe, suggested_universe)}. "
            f"Consider switching universes."
        )
    
    # Step 11: Generate suggested rephrases (for no-result cases)
    suggested_rephrases = generate_rephrases(original, entities)
    
    return RewriteResult(
        original=original,
        normalized=normalized,
        rewritten=rewritten,
        detected_entities=detected_entities,
        detected_universe=detected_universe,
        suggested_universe=suggested_universe,
        universe_mismatch=mismatch,
        hints=hints,
        suggested_rephrases=suggested_rephrases,
    )


# =============================================================================
# CLI for testing
# =============================================================================

if __name__ == "__main__":
    test_queries = [
        "who killed hayley",
        "elena vampire??",
        "klaus dad",
        "why cure work",
        "who is damien salvator",
        "pls tell me about bonny like idk who she is",
        "what hapened to the ring",
        "how did stefan die umm in the finale",
        "who are the michelsons",
        "malivoire monster thing",
        "caroline and claus",
        "when did hope become tribrid",
    ]
    
    print("Query Rewrite Test\n" + "=" * 60)
    for q in test_queries:
        result = normalize_query(q, "TVD")
        print(f"\nOriginal:   {result.original}")
        print(f"Normalized: {result.normalized}")
        print(f"Rewritten:  {result.rewritten}")
        if result.detected_entities:
            print(f"Entities:   {result.detected_entities}")
        if result.universe_mismatch:
            print(f"Mismatch:   Suggested {result.suggested_universe}")
        print()
