"""Unit tests for RRF score fusion, BM25, ChromaDB vector index, and hybrid reranking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import EmbeddingConfig
from src.ingestion.schemas import Chunk, ChunkMetadata
from src.retrieval.bm25_index import BM25Index, RetrievedChunk
from src.retrieval.hybrid import CrossFeatureReranker, HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_index import VectorIndex


def _make_chunk(doc_id: str, idx: int, section: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{idx}",
        text=text,
        metadata=ChunkMetadata(
            doc_id=doc_id,
            source_file=f"{doc_id}.md",
            section_title=section,
            chunk_index=idx,
            char_span=(0, len(text)),
            word_count=len(text.split()),
            strategy="markdown_512",
        ),
    )


def test_reciprocal_rank_fusion_exact_math() -> None:
    c1 = _make_chunk("doc_a", 0, "A", "PgBouncer ERR_POOL_EXHAUSTED_53300 pooling")
    c2 = _make_chunk("doc_b", 0, "B", "Kubernetes HPA stabilizationWindowSeconds")
    c3 = _make_chunk("doc_c", 0, "C", "PostgreSQL MVCC autovacuum tuning")

    bm25_hits = [
        RetrievedChunk(chunk=c1, score=5.0, rank=1, bm25_rank=1, bm25_score=5.0),
        RetrievedChunk(chunk=c2, score=3.0, rank=2, bm25_rank=2, bm25_score=3.0),
    ]
    vec_hits = [
        RetrievedChunk(chunk=c2, score=0.9, rank=1, vector_rank=1, vector_score=0.9),
        RetrievedChunk(chunk=c3, score=0.7, rank=2, vector_rank=2, vector_score=0.7),
        RetrievedChunk(chunk=c1, score=0.5, rank=3, vector_rank=3, vector_score=0.5),
    ]

    fused = reciprocal_rank_fusion(
        bm25_hits, vec_hits, rrf_k=60, bm25_weight=1.0, vector_weight=1.0, top_k=3
    )

    # c2 appears at rank 2 (BM25) + rank 1 (Vector): 1/62 + 1/61
    # c1 appears at rank 1 (BM25) + rank 3 (Vector): 1/61 + 1/63
    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    expected_c1 = (1.0 / 61.0) + (1.0 / 63.0)
    expected_c3 = 1.0 / 62.0

    assert [item.chunk.chunk_id for item in fused] == ["doc_b#0", "doc_a#0", "doc_c#0"]
    assert fused[0].rrf_score == pytest.approx(expected_c2, rel=1e-6)
    assert fused[1].rrf_score == pytest.approx(expected_c1, rel=1e-6)
    assert fused[2].rrf_score == pytest.approx(expected_c3, rel=1e-6)


def test_hybrid_retriever_end_to_end_with_chroma(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(
            "sql_pgbouncer",
            0,
            "Diagnosing ERR_POOL_EXHAUSTED_53300",
            "ERR_POOL_EXHAUSTED_53300 occurs when default_pool_size = 40 is saturated.",
        ),
        _make_chunk(
            "cloud_k8s",
            0,
            "HPA Scaling",
            "Configure stabilizationWindowSeconds 300 to avoid pod thrashing.",
        ),
        _make_chunk(
            "ml_drift",
            0,
            "PSI Monitoring",
            "PSI > 0.25 triggers automated retraining on drift detection.",
        ),
        _make_chunk(
            "sec_iam",
            0,
            "SEC-POL-014 OIDC",
            "Workload OIDC identity tokens expire after 15 minutes maximum TTL.",
        ),
    ]
    bm25 = BM25Index(chunks)
    bm25.save(tmp_path)
    vec = VectorIndex.build(
        chunks=chunks,
        index_dir=tmp_path,
        collection_name="test_collection",
        embedding_config=EmbeddingConfig(backend="tfidf_svd", svd_components=16),
    )
    retriever = HybridRetriever(bm25_index=bm25, vector_index=vec, reranker=CrossFeatureReranker())

    for mode in ("bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
        res = retriever.retrieve(
            "What causes ERR_POOL_EXHAUSTED_53300 when pool is saturated?",
            mode=mode,  # type: ignore[arg-type]
            top_k=2,
        )
        assert len(res.chunks) == 2
        assert res.chunks[0].chunk.metadata.doc_id == "sql_pgbouncer"
