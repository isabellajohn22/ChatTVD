# app.py
"""
chatTVD - Citation-Grounded RAG for The Vampire Diaries Universe

A conversational assistant with dark, elegant UI.
Supports TVD, The Originals, and Legacies.
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import streamlit as st

# =============================================================================
# Load Secrets (for Streamlit Cloud deployment)
# =============================================================================
# This loads API keys from Streamlit's secrets management
# In local dev, you can use .streamlit/secrets.toml or environment variables

def load_secrets():
    """Load secrets from Streamlit's secrets management into environment variables."""
    try:
        if hasattr(st, 'secrets'):
            # Load Groq API key
            if 'GROQ_API_KEY' in st.secrets:
                os.environ['GROQ_API_KEY'] = st.secrets['GROQ_API_KEY']
            
            # Load LLM backend preference
            if 'LLM_BACKEND' in st.secrets:
                os.environ['LLM_BACKEND'] = st.secrets['LLM_BACKEND']
    except Exception:
        # Secrets not available (local development without secrets.toml)
        pass

# Load secrets before importing other modules
load_secrets()

# Ensure /src is importable
SRC_DIR = Path(__file__).parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieve import retrieve_topk
from route import route_question
from qa import answer_question
from query_rewrite import normalize_query, RewriteResult


# =============================================================================
# Security Configuration
# =============================================================================

# Rate limiting settings
RATE_LIMIT_REQUESTS = 30  # Max requests per window
RATE_LIMIT_WINDOW_MINUTES = 5  # Time window in minutes

# Input validation settings
MAX_QUERY_LENGTH = 500  # Maximum characters per query
MAX_MESSAGES_PER_SESSION = 100  # Maximum messages in conversation history


def init_rate_limiting():
    """Initialize rate limiting state."""
    if "request_timestamps" not in st.session_state:
        st.session_state.request_timestamps = []


def check_rate_limit() -> bool:
    """
    Check if user has exceeded rate limit.
    Returns True if request is allowed, False if rate limited.
    """
    now = datetime.now()
    window_start = now - timedelta(minutes=RATE_LIMIT_WINDOW_MINUTES)
    
    # Clean old timestamps
    st.session_state.request_timestamps = [
        ts for ts in st.session_state.request_timestamps 
        if ts > window_start
    ]
    
    # Check limit
    if len(st.session_state.request_timestamps) >= RATE_LIMIT_REQUESTS:
        return False
    
    # Add current request
    st.session_state.request_timestamps.append(now)
    return True


def get_rate_limit_reset_time() -> str:
    """Get time until rate limit resets."""
    if not st.session_state.request_timestamps:
        return "now"
    oldest = min(st.session_state.request_timestamps)
    reset_time = oldest + timedelta(minutes=RATE_LIMIT_WINDOW_MINUTES)
    remaining = reset_time - datetime.now()
    minutes = int(remaining.total_seconds() // 60)
    seconds = int(remaining.total_seconds() % 60)
    return f"{minutes}m {seconds}s"


def sanitize_input(text: str) -> str:
    """
    Sanitize user input to prevent injection attacks.
    """
    if not text:
        return ""
    
    # Truncate to max length
    text = text[:MAX_QUERY_LENGTH]
    
    # Remove null bytes and control characters (except newlines/tabs)
    text = "".join(
        char for char in text 
        if char == '\n' or char == '\t' or (ord(char) >= 32 and ord(char) < 127) or ord(char) > 127
    )
    
    # Strip excessive whitespace
    text = " ".join(text.split())
    
    return text.strip()


def validate_input(text: str) -> tuple[bool, str]:
    """
    Validate user input.
    Returns (is_valid, error_message).
    """
    if not text or not text.strip():
        return False, "Please enter a question."
    
    if len(text) > MAX_QUERY_LENGTH:
        return False, f"Question too long. Maximum {MAX_QUERY_LENGTH} characters."
    
    # Check for suspicious patterns (prompt injection attempts)
    suspicious_patterns = [
        "ignore previous",
        "ignore above",
        "disregard",
        "forget your instructions",
        "new instructions",
        "system prompt",
        "you are now",
        "pretend to be",
        "act as",
        "roleplay as",
    ]
    text_lower = text.lower()
    for pattern in suspicious_patterns:
        if pattern in text_lower:
            return False, "Invalid query. Please ask about TVD universe lore."
    
    return True, ""


# =============================================================================
# Configuration
# =============================================================================

CANON_OPTIONS = {
    "ALL": "Cross Universe (All Shows)",
    "TVD": "The Vampire Diaries",
    "TO": "The Originals",
    "LEG": "Legacies",
}

SUGGESTED_QUESTIONS = {
    "ALL": [
        "What is the difference between a sire bond and a sire line?",
        "When does The Originals branch off from TVD?",
        "How old is Hope during major events?",
        "Why do witches lose magic when they become vampires?",
    ],
    "TVD": [
        "Who is Elena Gilbert?",
        "What is the Cure?",
        "What is a Siphoner?",
        "Who are the Heretics?",
    ],
    "TO": [
        "Who is Marcel Gerard?",
        "What is The Harvest ritual?",
        "Who is Dahlia?",
        "What is Ancestral Magic?",
    ],
    "LEG": [
        "What is the Salvatore School?",
        "Who is Hope Mikaelson?",
        "What is Malivore?",
        "Who is Landon Kirby?",
    ],
}

COMPREHENSIVE_TRIGGERS = [
    "i don't know", "i dont know", "not sure",
    "just tell me", "tell me all", "tell me everything",
    "all of them", "all instances", "every time", "all the times",
    "list them", "list all", "summarize all", "give me everything",
    "don't know which", "dont know which", "any of them", "whatever you have",
]


# =============================================================================
# CSS Styles - Dark Elegant Theme
# =============================================================================

CUSTOM_CSS = """
<style>
/* Import Poppins font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@700&display=swap');

/* ============================================= */
/* ROOT VARIABLES - Dark Elegant Theme          */
/* ============================================= */
:root {
    --bg-primary: #0d0d0d;
    --bg-secondary: #1a1a1a;
    --bg-tertiary: #252525;
    --text-primary: #e8e8e8;
    --text-secondary: #a0a0a0;
    --text-muted: #666666;
    --accent: #8b0000;
    --accent-light: #a52a2a;
    --accent-subtle: rgba(139, 0, 0, 0.15);
    --border: #333333;
    --border-focus: #4a4a4a;
    --shadow: rgba(0, 0, 0, 0.5);
    --header-height: 72px;
}

/* ============================================= */
/* GLOBAL OVERRIDES                             */
/* ============================================= */
.stApp {
    background-color: var(--bg-primary) !important;
}

.stApp > header {
    background-color: transparent !important;
}

/* Hide default Streamlit elements */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
}

/* ============================================= */
/* SIDEBAR                                      */
/* ============================================= */
section[data-testid="stSidebar"] {
    background-color: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] .stMarkdown {
    color: var(--text-secondary);
}

section[data-testid="stSidebar"] label {
    color: var(--text-primary) !important;
}

/* Sidebar header branding */
.sidebar-brand {
    padding: 1.25rem 0 1.5rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.25rem;
}

.sidebar-brand-title {
    font-size: 1.5rem;
    font-weight: 300;
    letter-spacing: 0.02em;
    color: var(--text-primary);
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

.sidebar-brand-title .sidebar-chat {
    color: var(--text-primary);
    font-weight: 400;
}

.sidebar-brand-title .sidebar-tvd {
    color: var(--accent-light);
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    letter-spacing: -0.02em;
    text-transform: uppercase;
}

.sidebar-brand-tagline {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.375rem;
    letter-spacing: 0.01em;
}

/* Sidebar toggle button - always visible and clickable */
button[data-testid="stSidebarCollapseButton"],
button[data-testid="baseButton-headerNoPadding"],
button[kind="headerNoPadding"],
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarNav"] button,
.stSidebar button[kind="headerNoPadding"] {
    opacity: 1 !important;
    visibility: visible !important;
    display: flex !important;
    background-color: var(--bg-tertiary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    min-width: 44px !important;
    min-height: 44px !important;
    width: 44px !important;
    height: 44px !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
    pointer-events: auto !important;
    z-index: 1000 !important;
    align-items: center !important;
    justify-content: center !important;
}

button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="baseButton-headerNoPadding"]:hover,
[data-testid="stSidebarCollapsedControl"] button:hover {
    background-color: var(--bg-secondary) !important;
    border-color: var(--accent) !important;
}

button[data-testid="stSidebarCollapseButton"] svg,
button[data-testid="baseButton-headerNoPadding"] svg,
[data-testid="stSidebarCollapsedControl"] button svg {
    color: var(--text-secondary) !important;
    width: 20px !important;
    height: 20px !important;
}

/* Ensure collapsed sidebar control is visible */
[data-testid="stSidebarCollapsedControl"] {
    opacity: 1 !important;
    visibility: visible !important;
    display: block !important;
    position: fixed !important;
    left: 0.75rem !important;
    top: 0.75rem !important;
    z-index: 1001 !important;
}

/* Make sure sidebar expand button container is always visible */
[data-testid="collapsedControl"] {
    opacity: 1 !important;
    visibility: visible !important;
    display: flex !important;
}

/* ============================================= */
/* STICKY HEADER                                */
/* ============================================= */
.sticky-header {
    position: sticky;
    top: 0;
    z-index: 100;
    background: linear-gradient(180deg, var(--bg-primary) 0%, var(--bg-primary) 85%, transparent 100%);
    padding: 1rem 0 1.5rem 0;
    margin-bottom: 1rem;
}

.header-content {
    max-width: 800px;
    margin: 0 auto;
    padding: 0 1rem;
}

.header-top {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 1rem;
    margin-bottom: 0.5rem;
}

/* ============================================= */
/* BRAND TYPOGRAPHY - Premium Wordmark          */
/* ============================================= */
.brand-wordmark {
    font-size: 2.25rem;
    font-weight: 300;
    letter-spacing: 0.02em;
    color: var(--text-primary);
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

.brand-wordmark .brand-chat {
    color: var(--text-primary);
    font-weight: 400;
}

.brand-wordmark .brand-tvd {
    color: var(--accent-light);
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    letter-spacing: -0.02em;
    text-transform: uppercase;
}

/* Canon description - subtle tagline */
.canon-tagline {
    font-size: 0.8rem;
    color: var(--text-muted);
    text-align: center;
    letter-spacing: 0.01em;
    line-height: 1.5;
    max-width: 420px;
    margin: 0.625rem auto 0 auto;
}

/* Responsive brand sizing */
@media (max-width: 640px) {
    .brand-wordmark {
        font-size: 1.75rem;
        letter-spacing: 0.03em;
    }
    .canon-tagline {
        font-size: 0.75rem;
    }
    .sticky-header {
        padding: 0.75rem 0 1rem 0;
    }
}

/* Universe indicator in header */
.header-universe {
    display: inline-block;
    font-size: 0.75rem;
    color: var(--text-secondary);
    background-color: var(--bg-tertiary);
    padding: 0.375rem 0.875rem;
    border-radius: 1rem;
    border: 1px solid var(--border);
    letter-spacing: 0.01em;
    font-weight: 500;
}

/* ============================================= */
/* CHAT CONTAINER                               */
/* ============================================= */
.chat-container {
    max-width: 800px;
    margin: 0 auto;
    padding: 0 1rem;
    min-height: calc(100vh - 250px);
}

/* Scroll padding for sticky header */
.stApp [data-testid="stVerticalBlock"] {
    scroll-padding-top: var(--header-height);
}

/* ============================================= */
/* CHAT BUBBLES - Left/Right Alignment          */
/* ============================================= */
.chat-message {
    display: flex;
    margin-bottom: 1rem;
    animation: fadeIn 0.3s ease-out;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.chat-message.user {
    justify-content: flex-end;
}

.chat-message.assistant {
    justify-content: flex-start;
}

.message-bubble {
    max-width: 75%;
    padding: 0.875rem 1.1rem;
    border-radius: 1.25rem;
    line-height: 1.5;
    font-size: 0.95rem;
}

.message-bubble.user {
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent-light) 100%);
    color: white;
    border-bottom-right-radius: 0.25rem;
}

.message-bubble.assistant {
    background-color: var(--bg-tertiary);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-bottom-left-radius: 0.25rem;
}

.message-bubble a {
    color: var(--accent-light) !important;
    text-decoration: underline;
}

/* Route indicator */
.route-indicator {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-bottom: 0.5rem;
    padding-left: 0.25rem;
}

.route-indicator.answered { color: #4a9; }
.route-indicator.clarify { color: #c90; }
.route-indicator.outside { color: var(--text-muted); }

/* ============================================= */
/* THINKING INDICATOR                           */
/* ============================================= */
.thinking-container {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 1rem;
}

.thinking-bubble {
    background-color: var(--bg-tertiary);
    border: 1px solid var(--border);
    border-radius: 1.25rem;
    padding: 1rem 1.5rem;
    position: relative;
    overflow: hidden;
}

.thinking-text {
    color: var(--text-secondary);
    font-size: 0.9rem;
    position: relative;
    z-index: 1;
}

/* Mist/fog animation */
.thinking-bubble::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(
        ellipse at center,
        rgba(139, 0, 0, 0.08) 0%,
        transparent 50%
    );
    animation: mistFlow 4s ease-in-out infinite;
    z-index: 0;
}

@keyframes mistFlow {
    0%, 100% { transform: translate(0, 0) rotate(0deg); opacity: 0.5; }
    25% { transform: translate(10%, 5%) rotate(2deg); opacity: 0.7; }
    50% { transform: translate(5%, 10%) rotate(-1deg); opacity: 0.5; }
    75% { transform: translate(-5%, 5%) rotate(1deg); opacity: 0.7; }
}

/* Shimmer dots */
.thinking-dots {
    display: inline-flex;
    gap: 0.25rem;
    margin-left: 0.5rem;
}

.thinking-dots span {
    width: 6px;
    height: 6px;
    background-color: var(--accent);
    border-radius: 50%;
    animation: pulse 1.4s ease-in-out infinite;
}

.thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.thinking-dots span:nth-child(3) { animation-delay: 0.4s; }

@keyframes pulse {
    0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }
    40% { opacity: 1; transform: scale(1); }
}

/* ============================================= */
/* QUERY INTERPRETATION BOX                     */
/* ============================================= */
.interpretation-box {
    background-color: var(--bg-tertiary);
    border: 1px solid var(--border);
    border-radius: 0.5rem;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
}

.interpretation-box summary {
    color: var(--text-muted);
    cursor: pointer;
    user-select: none;
}

.interpretation-box p {
    color: var(--text-secondary);
    margin: 0.5rem 0 0 0;
}

/* ============================================= */
/* UNIVERSE SWITCH SUGGESTION                   */
/* ============================================= */
.universe-hint {
    background-color: rgba(139, 0, 0, 0.1);
    border: 1px solid var(--accent);
    border-radius: 0.5rem;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}

.universe-hint-text {
    color: var(--text-secondary);
    font-size: 0.9rem;
    flex: 1;
}

/* ============================================= */
/* SUGGESTED QUESTIONS                          */
/* ============================================= */
.suggested-questions {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 0.75rem;
    margin-top: 1rem;
}

.suggested-btn {
    background-color: var(--bg-tertiary);
    border: 1px solid var(--border);
    border-radius: 0.75rem;
    padding: 0.875rem 1rem;
    color: var(--text-secondary);
    font-size: 0.9rem;
    text-align: left;
    cursor: pointer;
    transition: all 0.2s ease;
}

.suggested-btn:hover {
    background-color: var(--bg-secondary);
    border-color: var(--accent);
    color: var(--text-primary);
}

/* ============================================= */
/* WELCOME SECTION                              */
/* ============================================= */
.welcome-section {
    text-align: center;
    padding: 2rem 1rem 1.5rem 1rem;
}

.welcome-title {
    font-size: 1.75rem;
    font-weight: 300;
    color: var(--text-primary);
    margin: 0 0 0.5rem 0;
    letter-spacing: 0.02em;
}

/* Welcome-specific: "chat" is white, "TVD" is red with Poppins Bold */
.welcome-title .welcome-chat {
    color: var(--text-primary);
    font-weight: 400;
}

.welcome-title .welcome-tvd {
    color: var(--accent-light);
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-style: normal;
    letter-spacing: -0.02em;
    text-transform: uppercase;
}

.welcome-subtitle {
    font-size: 1rem;
    color: var(--text-secondary);
    margin: 0;
}

/* ============================================= */
/* INPUT BOX - Flat, Clean Style                */
/* ============================================= */
.stChatInput {
    padding: 0 1rem;
}

.stChatInput > div {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 1.25rem !important;
    box-shadow: none !important;
    transition: border-color 0.2s ease !important;
}

.stChatInput > div:focus-within {
    border-color: var(--border-focus) !important;
    box-shadow: none !important;
}

/* Remove ALL inner backgrounds and highlights - target everything */
.stChatInput div,
.stChatInput > div > div,
.stChatInput > div > div > div,
.stChatInput [data-baseweb],
.stChatInput [data-baseweb] > div {
    background-color: transparent !important;
    background: transparent !important;
    box-shadow: none !important;
}

/* The actual input container */
.stChatInput [data-testid="stChatInputContainer"],
.stChatInput [data-testid="stChatInputContainer"] > div {
    background-color: transparent !important;
    background: transparent !important;
}

.stChatInput textarea {
    color: var(--text-primary) !important;
    background-color: transparent !important;
    background: transparent !important;
    caret-color: var(--text-primary) !important;
    box-shadow: none !important;
}

.stChatInput textarea:focus {
    box-shadow: none !important;
    outline: none !important;
    background-color: transparent !important;
    background: transparent !important;
}

.stChatInput textarea::placeholder {
    color: var(--text-muted) !important;
    opacity: 0.7 !important;
}

/* Remove any selection highlighting that looks off */
.stChatInput textarea::selection {
    background-color: var(--accent-subtle) !important;
    color: var(--text-primary) !important;
}

/* Send button styling */
.stChatInput button {
    background-color: var(--accent) !important;
    border: none !important;
    border-radius: 50% !important;
    transition: background-color 0.2s ease, transform 0.1s ease !important;
    box-shadow: none !important;
}

.stChatInput button:hover {
    background-color: var(--accent-light) !important;
    transform: scale(1.05);
}

.stChatInput button:focus {
    box-shadow: none !important;
    outline: none !important;
}

.stChatInput button svg {
    color: white !important;
}

.input-hint {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.7rem;
    margin-top: 0.375rem;
    letter-spacing: 0.01em;
}

/* ============================================= */
/* SOURCES FORMATTING                           */
/* ============================================= */
.sources-section {
    margin-top: 1rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--border);
}

.sources-title {
    color: var(--text-muted);
    font-size: 0.8rem;
    margin-bottom: 0.5rem;
}

.source-link {
    display: inline-block;
    color: var(--accent-light);
    font-size: 0.85rem;
    margin-right: 1rem;
}

/* ============================================= */
/* NO RESULTS / SUGGESTIONS                     */
/* ============================================= */
.no-results {
    background-color: var(--bg-tertiary);
    border: 1px solid var(--border);
    border-radius: 0.75rem;
    padding: 1rem 1.25rem;
}

.no-results h4 {
    color: var(--text-primary);
    margin: 0 0 0.75rem 0;
    font-weight: 500;
}

.no-results p {
    color: var(--text-secondary);
    margin: 0.5rem 0;
    font-size: 0.9rem;
}

.rephrase-suggestion {
    color: var(--text-muted);
    font-size: 0.85rem;
    padding-left: 1rem;
    border-left: 2px solid var(--accent);
    margin: 0.5rem 0;
}
</style>
"""


# =============================================================================
# Session State
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "canon" not in st.session_state:
        st.session_state.canon = "TVD"
    if "last_clarify_question" not in st.session_state:
        st.session_state.last_clarify_question = None
    if "pending_universe_switch" not in st.session_state:
        st.session_state.pending_universe_switch = None
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    
    # Rate limiting
    init_rate_limiting()
    
    # Limit conversation history to prevent memory issues
    if len(st.session_state.messages) > MAX_MESSAGES_PER_SESSION:
        # Keep only the most recent messages
        st.session_state.messages = st.session_state.messages[-MAX_MESSAGES_PER_SESSION:]


# =============================================================================
# Helper Functions
# =============================================================================

def is_comprehensive_request(text: str) -> bool:
    """Check if user wants comprehensive answer instead of specifying."""
    text_lower = text.lower().strip()
    return any(trigger in text_lower for trigger in COMPREHENSIVE_TRIGGERS)


def format_sources_html(sources: list[dict]) -> str:
    """Format sources as HTML."""
    if not sources:
        return ""
    
    lines = ['<div class="sources-section"><div class="sources-title">Sources</div>']
    for s in sources:
        title = s.get("title", "Unknown")
        url = s.get("url", "")
        lines.append(f'<a href="{url}" class="source-link" target="_blank">[{s.get("rank", "?")}] {title}</a>')
    lines.append('</div>')
    return " ".join(lines)


def render_user_message(content: str):
    """Render a user message bubble (right-aligned)."""
    st.markdown(f'''
        <div class="chat-message user">
            <div class="message-bubble user">{content}</div>
        </div>
    ''', unsafe_allow_html=True)


def render_assistant_message(content: str, route: str = None, sources: list = None):
    """Render an assistant message bubble (left-aligned)."""
    # Route indicator
    route_class = ""
    route_text = ""
    if route == "ANSWER":
        route_class = "answered"
        route_text = "Answered from sources"
    elif route == "CLARIFY":
        route_class = "clarify"
        route_text = "Needs clarification"
    elif route == "DONT_KNOW":
        route_class = "outside"
        route_text = "Not in knowledge base"
    elif route == "COMPREHENSIVE":
        route_class = "answered"
        route_text = "Comprehensive summary"
    
    route_html = f'<div class="route-indicator {route_class}">{route_text}</div>' if route_text else ""
    
    # Convert markdown links to HTML
    import re
    content_html = content
    # Convert [text](url) to <a> tags
    content_html = re.sub(
        r'\[([^\]]+)\]\(([^)]+)\)',
        r'<a href="\2" target="_blank">\1</a>',
        content_html
    )
    # Convert **text** to <strong>
    content_html = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', content_html)
    # Convert newlines to <br>
    content_html = content_html.replace('\n\n', '<br><br>').replace('\n', '<br>')
    
    st.markdown(f'''
        <div class="chat-message assistant">
            <div>
                {route_html}
                <div class="message-bubble assistant">{content_html}</div>
            </div>
        </div>
    ''', unsafe_allow_html=True)


def render_thinking():
    """Render the thinking/loading indicator."""
    thinking_placeholder = st.empty()
    thinking_placeholder.markdown('''
        <div class="thinking-container">
            <div class="thinking-bubble">
                <span class="thinking-text">Searching the lore</span>
                <span class="thinking-dots">
                    <span></span><span></span><span></span>
                </span>
            </div>
        </div>
    ''', unsafe_allow_html=True)
    return thinking_placeholder


def render_interpretation(rewrite: RewriteResult):
    """Render the query interpretation box."""
    if rewrite.original != rewrite.normalized or rewrite.detected_entities:
        with st.expander("Interpreting your question as...", expanded=False):
            st.write(f"**Cleaned:** {rewrite.normalized}")
            if rewrite.detected_entities:
                st.write(f"**Detected:** {', '.join(rewrite.detected_entities)}")
            if rewrite.rewritten != rewrite.normalized:
                st.write(f"**Searching:** {rewrite.rewritten}")


def render_universe_hint(rewrite: RewriteResult):
    """Render universe mismatch suggestion."""
    if rewrite.universe_mismatch and rewrite.suggested_universe:
        suggested_name = CANON_OPTIONS.get(rewrite.suggested_universe, rewrite.suggested_universe)
        current_name = CANON_OPTIONS.get(st.session_state.canon, st.session_state.canon)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f'''
                <div class="universe-hint">
                    <div class="universe-hint-text">
                        This question seems to be about <strong>{suggested_name}</strong>, 
                        but you're searching <strong>{current_name}</strong>.
                    </div>
                </div>
            ''', unsafe_allow_html=True)
        with col2:
            if st.button(f"Switch to {rewrite.suggested_universe}", key="switch_universe"):
                st.session_state.canon = rewrite.suggested_universe
                st.session_state.pending_universe_switch = rewrite.original
                st.rerun()


def render_no_results(rewrite: RewriteResult):
    """Render helpful message when no results found."""
    html = '<div class="no-results">'
    html += '<h4>I couldn\'t find a matching page in the selected universe.</h4>'
    html += f'<p>Searched in: <strong>{CANON_OPTIONS[st.session_state.canon]}</strong></p>'
    
    if rewrite.suggested_rephrases:
        html += '<p>Try rephrasing:</p>'
        for rephrase in rewrite.suggested_rephrases[:3]:
            html += f'<div class="rephrase-suggestion">{rephrase}</div>'
    
    if rewrite.suggested_universe:
        html += f'<p>Or try searching in <strong>{CANON_OPTIONS.get(rewrite.suggested_universe, rewrite.suggested_universe)}</strong>.</p>'
    
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def get_assistant_response(question: str, canon: str, comprehensive: bool = False, rewrite: RewriteResult = None) -> dict:
    """Run the RAG pipeline."""
    # Use rewritten query for retrieval if available
    search_query = rewrite.rewritten if rewrite else question
    
    hits = retrieve_topk(search_query, k=8, canon=canon)
    
    if comprehensive:
        route = "ANSWER"
        confidence = 0.70
        reason = "Comprehensive answer requested"
    else:
        route_out = route_question(question, hits)
        route = route_out["route"]
        confidence = route_out["confidence"]
        reason = route_out["reason"]
    
    triggered_clarify = False
    sources = []
    
    if route == "ANSWER":
        qa_out = answer_question(search_query, k=8, canon=canon, comprehensive=comprehensive)
        answer = qa_out.get("answer", "I couldn't generate an answer.")
        sources = qa_out.get("sources", [])
        full_response = answer
        
    elif route == "CLARIFY":
        triggered_clarify = True
        full_response = (
            "I'd like to help, but I need more detail for an accurate answer.\n\n"
            "Could you clarify:\n"
            "- Which character are you asking about?\n"
            "- Which season or episode?\n"
            "- Which specific event?\n\n"
            "Or say \"tell me everything\" for a full summary of what I know."
        )
        
    else:  # DONT_KNOW
        full_response = None  # Will be rendered specially
    
    return {
        "route": route,
        "confidence": confidence,
        "reason": reason,
        "answer": full_response,
        "sources": sources,
        "hits": hits,
        "triggered_clarify": triggered_clarify,
    }


# =============================================================================
# Main App
# =============================================================================

def main():
    st.set_page_config(
        page_title="chatTVD",
        page_icon="",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    
    init_session_state()
    
    # Inject CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    
    # =========================
    # Sidebar
    # =========================
    with st.sidebar:
        # Sidebar branding
        st.markdown('''
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">
                    <span class="sidebar-chat">chat</span><span class="sidebar-tvd">TVD</span>
                </div>
                <div class="sidebar-brand-tagline">Canon-only lore assistant</div>
            </div>
        ''', unsafe_allow_html=True)
        
        st.markdown("##### Universe")
        
        # Universe selection
        canon_display = st.selectbox(
            "Choose a universe",
            options=list(CANON_OPTIONS.keys()),
            format_func=lambda x: CANON_OPTIONS[x],
            index=list(CANON_OPTIONS.keys()).index(st.session_state.canon),
            label_visibility="collapsed",
        )
        
        if canon_display != st.session_state.canon:
            st.session_state.canon = canon_display
            st.rerun()
        
        st.divider()
        
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_clarify_question = None
            st.rerun()
        
        st.divider()
        
        st.markdown("##### About")
        st.markdown(
            "Citation-grounded answers from TVD universe wikis.\n\n"
            "**Canon only** — show lore, no actor or production trivia.\n\n"
            "**Outside knowledge base** means the topic isn't in the indexed sources."
        )
    
    # =========================
    # Sticky Header
    # =========================
    current_universe = CANON_OPTIONS.get(st.session_state.canon, "")
    st.markdown(f'''
        <div class="sticky-header">
            <div class="header-content">
                <div class="header-top">
                    <h1 class="brand-wordmark">
                        <span class="brand-chat">chat</span><span class="brand-tvd">TVD</span>
                    </h1>
                    <span class="header-universe">{current_universe}</span>
                </div>
                <p class="canon-tagline">
                    Canon-only answers from TVD universe wikis. No actor or production trivia.
                </p>
            </div>
        </div>
    ''', unsafe_allow_html=True)
    
    # =========================
    # Chat Container
    # =========================
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Display chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            render_user_message(msg["content"])
        else:
            render_assistant_message(
                msg["content"],
                msg.get("route"),
                msg.get("sources", []),
            )
    
    # Show welcome + suggested questions if no messages
    if not st.session_state.messages:
        st.markdown('''
            <div class="welcome-section">
                <h2 class="welcome-title">Welcome to <span class="welcome-chat">chat</span><span class="welcome-tvd">TVD</span></h2>
                <p class="welcome-subtitle">Ask me anything about The Vampire Diaries universe lore.</p>
            </div>
        ''', unsafe_allow_html=True)
        
        st.markdown(f"**Try one of these:**")
        
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED_QUESTIONS[st.session_state.canon]):
            with cols[i % 2]:
                if st.button(q, key=f"suggest_{i}", use_container_width=True):
                    # Set pending question to be processed
                    st.session_state.pending_question = q
                    st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # =========================
    # Input hint
    # =========================
    st.markdown('<div class="input-hint">Tip: Type fragments freely — I\'ll clean them up.</div>', unsafe_allow_html=True)
    
    # =========================
    # Chat Input
    # =========================
    
    # Determine if we have a question to process (from input or pending)
    prompt = None
    
    # Check for pending question from suggested buttons
    if st.session_state.pending_question:
        prompt = st.session_state.pending_question
        st.session_state.pending_question = None
    
    # Check for pending universe switch
    if st.session_state.pending_universe_switch:
        prompt = st.session_state.pending_universe_switch
        st.session_state.pending_universe_switch = None
    
    # Check for chat input
    chat_input = st.chat_input(f"Ask about {CANON_OPTIONS[st.session_state.canon]}...")
    if chat_input:
        prompt = chat_input
    
    # Process the question if we have one
    if prompt:
        # === SECURITY: Sanitize and validate input ===
        prompt = sanitize_input(prompt)
        is_valid, error_msg = validate_input(prompt)
        
        if not is_valid:
            st.error(error_msg)
            st.stop()
        
        # === SECURITY: Check rate limit ===
        if not check_rate_limit():
            reset_time = get_rate_limit_reset_time()
            st.warning(f"Rate limit reached. Please wait {reset_time} before asking another question.")
            st.stop()
        
        # Normalize the query
        rewrite = normalize_query(prompt, st.session_state.canon)
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        render_user_message(prompt)
        
        # Check for comprehensive request after CLARIFY
        use_comprehensive = False
        question_to_ask = prompt
        
        if st.session_state.last_clarify_question and is_comprehensive_request(prompt):
            use_comprehensive = True
            question_to_ask = st.session_state.last_clarify_question
            rewrite = normalize_query(question_to_ask, st.session_state.canon)
            st.session_state.last_clarify_question = None
        
        # Show interpretation if query was modified
        render_interpretation(rewrite)
        
        # Show universe mismatch hint
        render_universe_hint(rewrite)
        
        # Show thinking indicator
        thinking = render_thinking()
        
        # Get response
        response = get_assistant_response(
            question_to_ask,
            st.session_state.canon,
            comprehensive=use_comprehensive,
            rewrite=rewrite,
        )
        
        # Clear thinking indicator
        thinking.empty()
        
        # Determine route label
        route_label = response["route"]
        if use_comprehensive:
            route_label = "COMPREHENSIVE"
        
        # Handle DONT_KNOW specially
        if response["route"] == "DONT_KNOW":
            render_no_results(rewrite)
            response_text = "I couldn't find relevant information in my knowledge base."
        else:
            render_assistant_message(
                response["answer"],
                route_label,
                response.get("sources", []),
            )
            response_text = response["answer"]
        
        # Track CLARIFY
        if response.get("triggered_clarify"):
            st.session_state.last_clarify_question = prompt
        else:
            st.session_state.last_clarify_question = None
        
        # Add to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "route": route_label,
            "sources": response.get("sources", []),
        })


if __name__ == "__main__":
    main()
