"""Grounded generation engine with relevance gating, abstention, and citation validation."""

from __future__ import annotations

import re
import time

from pydantic import BaseModel, Field

from src.generation.providers import ExtractiveFallbackProvider, LLMProvider, resolve_provider
from src.retrieval.bm25_index import RetrievedChunk
from src.retrieval.tokenizer import tokenize

CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.-]+#\d+)\]")
POLICY_OR_ERR_CODE_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:[-_][A-Z0-9]+)+)\b"
)
ABSTENTION_TEXT = (
    "Insufficient context: the retrieved knowledge base excerpts do not contain "
    "enough evidence to answer this question."
)


class GenerationResult(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    provider: str
    relevance_score: float = 0.0
    latency_ms: float = 0.0


def extract_citations(answer: str) -> list[str]:
    """Extract unique [doc_id#chunk_index] citations in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.findall(answer):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def assess_context_relevance(question: str, chunks: list[RetrievedChunk]) -> float:
    """Compute a normalized [0, 1] grounding relevance score between question and retrieved chunks.

    Combines best-chunk query token coverage, union top-k coverage, and strict penalties
    when explicit policy/error identifiers in the question are absent from all retrieved text.
    """
    if not chunks:
        return 0.0

    q_tokens = set(tokenize(question))
    if not q_tokens:
        return 0.0

    union_tokens: set[str] = set()
    best_chunk_cov = 0.0
    combined_raw_text_parts: list[str] = []

    for item in chunks[:5]:
        combined_text = f"{item.chunk.metadata.section_title} {item.chunk.text}"
        combined_raw_text_parts.append(combined_text)
        c_tokens = set(tokenize(combined_text))
        union_tokens.update(c_tokens)
        cov = len(q_tokens & c_tokens) / len(q_tokens)
        if cov > best_chunk_cov:
            best_chunk_cov = cov

    union_cov = len(q_tokens & union_tokens) / len(q_tokens)
    base_score = 0.65 * best_chunk_cov + 0.35 * union_cov

    full_context_lower = "\n".join(combined_raw_text_parts).lower()

    # Check explicit uppercase codes/policy IDs (e.g., SEC-POL-099, ERR_POOL_EXHAUSTED_53300)
    explicit_codes = POLICY_OR_ERR_CODE_RE.findall(question)
    if explicit_codes:
        missing_codes = [code for code in explicit_codes if code.lower() not in full_context_lower]
        if missing_codes:
            base_score *= 0.30

    # Check non-sentence-initial named entities / acronyms (e.g., DynamoDB, ClickHouse, Solaris, Kafka)
    named_entities = re.findall(r"(?<!^)\b(?:[A-Z][a-zA-Z0-9-]{2,}|[A-Z]{2,}[0-9]*)\b", question)
    if named_entities:
        missing_entities = [
            ent
            for ent in named_entities
            if ent.lower() not in full_context_lower
            and not (ent.endswith("s") and len(ent) > 3 and ent[:-1].lower() in full_context_lower)
        ]
        if missing_entities:
            # Penalize proportionally when multiple proper/technical entities are absent
            miss_ratio = len(missing_entities) / len(named_entities)
            base_score *= max(0.35, 1.0 - 0.65 * miss_ratio)

    # Check whether rare multi-char technical tokens in the question have zero lexical presence
    rare_missing_penalty = 1.0
    if union_cov < 0.42:
        rare_missing_penalty = 0.65

    return round(min(1.0, base_score * rare_missing_penalty), 4)


class GroundedGenerator:
    """Orchestrates abstention gating, LLM/fallback generation, and citation verification."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        abstention_threshold: float = 0.34,
        temperature: float = 0.0,
    ) -> None:
        self.provider = provider or resolve_provider()
        self.abstention_threshold = abstention_threshold
        self.temperature = temperature

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GenerationResult:
        """Generate a grounded, cited answer or abstain if relevance is below threshold."""
        t0 = time.perf_counter()
        relevance = assess_context_relevance(question, chunks)

        if not chunks or relevance < self.abstention_threshold:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return GenerationResult(
                answer=ABSTENTION_TEXT,
                citations=[],
                abstained=True,
                provider=self.provider.name,
                relevance_score=relevance,
                latency_ms=round(elapsed, 3),
            )

        try:
            raw_answer = self.provider.generate(
                question=question,
                chunks=chunks,
                temperature=self.temperature,
            )
        except Exception:
            # Resilient fallback if an optional remote API key errors or times out
            fallback = ExtractiveFallbackProvider()
            raw_answer = fallback.generate(question=question, chunks=chunks)

        abstained = raw_answer.lower().strip().startswith("insufficient context")
        valid_ids = {item.chunk.chunk_id for item in chunks}
        extracted = extract_citations(raw_answer)
        verified_citations = [cid for cid in extracted if cid in valid_ids]

        if abstained:
            verified_citations = []

        elapsed = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            answer=raw_answer,
            citations=verified_citations,
            abstained=abstained,
            provider=self.provider.name,
            relevance_score=relevance,
            latency_ms=round(elapsed, 3),
        )
