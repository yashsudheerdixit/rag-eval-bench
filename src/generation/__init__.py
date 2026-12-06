"""Grounded generation and citation package."""

from src.generation.engine import (
    ABSTENTION_TEXT,
    GenerationResult,
    GroundedGenerator,
    assess_context_relevance,
    extract_citations,
)
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt, format_context_block
from src.generation.providers import (
    ExtractiveFallbackProvider,
    GeminiProvider,
    GroqProvider,
    LLMProvider,
    resolve_provider,
)

__all__ = [
    "ABSTENTION_TEXT",
    "ExtractiveFallbackProvider",
    "GeminiProvider",
    "GenerationResult",
    "GroundedGenerator",
    "GroqProvider",
    "LLMProvider",
    "SYSTEM_PROMPT",
    "assess_context_relevance",
    "build_user_prompt",
    "extract_citations",
    "format_context_block",
    "resolve_provider",
]
