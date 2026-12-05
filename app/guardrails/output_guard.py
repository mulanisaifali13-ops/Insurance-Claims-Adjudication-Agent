"""Retrieval and output guardrails (deterministic)."""

import re

from app.guardrails.input_guard import detect_injection
from app.schemas.state import RetrievedChunk

LEGAL_ADVICE_PATTERNS = (
    re.compile(r"\byou should (?:sue|file a lawsuit|hire an attorney)\b", re.I),
    re.compile(r"\bthis constitutes legal advice\b", re.I),
    re.compile(r"\bas your (?:lawyer|attorney)\b", re.I),
)


def filter_injected_chunks(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[str]]:
    """Retrieval guardrail: drop retrieved text that carries instructions
    (possible with user-uploaded policies). Returns (kept, dropped_ids)."""
    kept, dropped = [], []
    for chunk in chunks:
        if detect_injection(chunk.text):
            dropped.append(chunk.chunk_id)
        else:
            kept.append(chunk)
    return kept, dropped


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[^a-z0-9$%' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str, min_overlap: float = 0.8) -> bool:
    """True when the quote appears in the chunk text (exact after normalisation,
    or at least `min_overlap` of its words appear in one contiguous window).
    A quote elided with '...' must match segment by segment."""
    segments = [seg for seg in re.split(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*", quote) if len(seg.split()) >= 2]
    if len(segments) > 1:
        return all(_segment_in_text(seg, text, min_overlap) for seg in segments)
    return _segment_in_text(segments[0] if segments else quote, text, min_overlap)


def _segment_in_text(quote: str, text: str, min_overlap: float) -> bool:
    q, t = normalize(quote), normalize(text)
    if not q:
        return False
    if q in t:
        return True
    q_words, t_words = q.split(), t.split()
    if len(q_words) < 4:
        return False
    window = len(q_words)
    q_set = set(q_words)
    for start in range(0, max(1, len(t_words) - window + 1)):
        segment = set(t_words[start:start + window + 2])
        if len(q_set & segment) / len(q_set) >= min_overlap:
            return True
    return False


def find_banned_output(text: str) -> list[str]:
    return [p.pattern for p in LEGAL_ADVICE_PATTERNS if p.search(text)]
