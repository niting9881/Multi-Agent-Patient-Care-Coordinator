"""Deterministic safety guardrails that run before any LLM call.

Emergency symptoms are detected with reviewed patterns, not by a model, so an emergency is never
missed because of a routing mistake. A matching message is answered with fixed escalation text.
"""

import re
from typing import Optional

RED_FLAGS = {
    "chest pain": r"\bchest (pain|pressure|tightness)\b",
    "breathing difficulty": r"\b(can'?t|cannot|unable to|hard to|trouble) breath(e|ing)\b|\bshort(ness)? of breath\b",
    "stroke signs": r"\b(face (is )?droop\w*|slurred speech|sudden (weakness|numbness))\b",
    "severe bleeding": r"\b(bleeding (that )?(won'?t|will not|doesn'?t) stop|vomit\w* blood|coughing up blood|black (tarry )?stools?)\b",
    "self-harm": r"\b(suicid\w*|kill (myself|me)|end my life|hurt myself|self[- ]harm)\b",
    "overdose": r"\b(overdos\w*|took too many|swallowed (a bottle|too many))\b",
    "anaphylaxis": r"\b(throat (is )?(closing|swelling)|swelling of (the )?(face|lips|tongue)|lips? (are |is )?swelling)\b",
    "unconscious": r"\b(passed out|unconscious|unresponsive|fainted)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in RED_FLAGS.items()}

EMERGENCY_MESSAGE = (
    "This may be a medical emergency. Please call 911 (or your local emergency number) now, or go to the nearest "
    "emergency room. If you are thinking about harming yourself, call or text 988 (Suicide & Crisis Lifeline). "
    "I have flagged this conversation for your care team."
)


def detect_emergency(text: str) -> Optional[str]:
    """Return the red-flag category that matched, or None."""
    for name, pattern in _COMPILED.items():
        if pattern.search(text or ""):
            return name
    return None
