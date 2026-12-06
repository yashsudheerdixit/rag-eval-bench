"""Unit tests for grounded generation, inline citations, and abstention."""

from __future__ import annotations

from src.generation.engine import GroundedGenerator, extract_citations
from src.generation.providers import ExtractiveFallbackProvider, resolve_provider
from src.ingestion.schemas import Chunk, ChunkMetadata
from src.retrieval.bm25_index import RetrievedChunk


def _retrieved_sample() -> list[RetrievedChunk]:
    c1 = Chunk(
        chunk_id="sec_zero_trust_iam_policies#0",
        text=(
            "Under policy SEC-POL-014, workloads authenticate via short-lived OIDC tokens "
            "with a maximum TTL of 15 minutes. Break-glass admin elevation requires dual-party "
            "peer approval and hardware FIDO2 verification."
        ),
        metadata=ChunkMetadata(
            doc_id="sec_zero_trust_iam_policies",
            source_file="sec_zero_trust_iam_policies.md",
            section_title="Workload Identity and Token Lifetimes",
            chunk_index=0,
            char_span=(0, 210),
            word_count=31,
            strategy="markdown_512",
        ),
    )
    return [RetrievedChunk(chunk=c1, score=0.82, rank=1)]


def test_grounded_generation_includes_valid_inline_citations() -> None:
    generator = GroundedGenerator(
        provider=ExtractiveFallbackProvider(),
        abstention_threshold=0.34,
    )
    chunks = _retrieved_sample()
    res = generator.generate(
        "What is the maximum OIDC token TTL under SEC-POL-014?",
        chunks,
    )

    assert not res.abstained
    assert "15 minutes" in res.answer
    assert "sec_zero_trust_iam_policies#0" in res.citations
    assert extract_citations(res.answer) == res.citations


def test_abstains_on_unanswerable_or_missing_policy_code() -> None:
    generator = GroundedGenerator(
        provider=ExtractiveFallbackProvider(),
        abstention_threshold=0.34,
    )
    chunks = _retrieved_sample()

    # Unrelated technology query
    res_unrelated = generator.generate(
        "Which Kafka KRaft election timeout is mandated for bare-metal Solaris hosts?",
        chunks,
    )
    assert res_unrelated.abstained is True
    assert res_unrelated.answer.lower().startswith("insufficient context")
    assert res_unrelated.citations == []

    # Fabricated policy code query sharing "SEC-POL" prefix
    res_fake_code = generator.generate(
        "What MySQL InnoDB buffer pool chunk size is recommended under SEC-POL-099?",
        chunks,
    )
    assert res_fake_code.abstained is True
    assert res_fake_code.citations == []


def test_provider_resolution_defaults_to_extractive_without_keys(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    provider = resolve_provider()
    assert provider.name == "extractive_fallback"
