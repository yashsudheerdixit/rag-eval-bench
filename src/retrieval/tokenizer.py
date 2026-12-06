"""Shared lexical tokenization utilities for BM25, reranking, and grounding."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)

RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
SUBTOKEN_SPLIT_RE = re.compile(r"[_./:-]+")


def _light_singularize(token: str) -> str:
    """Normalize simple English plurals consistently across index and query tokens."""
    if len(token) > 4 and token.endswith("ies") and not token.endswith(("eies", "aies")):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is", "as")):
        return token[:-1]
    return token


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text preserving exact identifiers and adding split sub-tokens.

    For example, `ERR_POOL_EXHAUSTED_53300` yields `err_pool_exhausted_53300` plus
    `err`, `pool`, `exhausted`, `53300` so both exact flag queries and conceptual
    keyword queries match reliably.
    """
    tokens: list[str] = []
    for raw in RAW_TOKEN_RE.findall(text):
        lowered = raw.lower().strip("._:/-")
        if not lowered:
            continue
        if remove_stopwords and lowered in STOPWORDS:
            continue
        parts = [p for p in SUBTOKEN_SPLIT_RE.split(lowered) if p]
        if len(parts) > 1:
            tokens.append(lowered)
            for part in parts:
                if remove_stopwords and part in STOPWORDS:
                    continue
                if len(part) > 1 or part.isdigit():
                    tokens.append(_light_singularize(part))
        else:
            tokens.append(_light_singularize(lowered))
    return tokens


def extract_identifiers(text: str) -> set[str]:
    """Extract technical identifiers, error codes, policy IDs, and multi-digit/decimal numbers."""
    ids: set[str] = set()
    for match in re.findall(
        r"\b[A-Z][A-Z0-9_-]{2,}\b|\b[a-z]+_[a-z0-9_]+\b|\b\d{2,}(?:\.\d+)?%?\b|\b\d+\.\d+%?\b|\b\d+%\b",
        text,
    ):
        cleaned = match.lower().strip(".,:;()[]{}")
        if cleaned:
            ids.add(cleaned)
    return ids
