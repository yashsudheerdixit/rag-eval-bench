"""Unit tests for retrieval and generation evaluation metric edge cases."""

from __future__ import annotations

import pytest

from src.eval.metrics import (
    abstention_summary,
    answer_relevancy_score,
    citation_accuracy_score,
    context_precision_at_k,
    faithfulness_score,
    ndcg_at_k,
    p95_latency_ms,
    recall_at_k,
    reciprocal_rank,
)
from src.ingestion.schemas import Chunk, ChunkMetadata
from src.retrieval.bm25_index import RetrievedChunk


def test_retrieval_metrics_edge_cases() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "d"], k=3) == pytest.approx(0.5)
    assert recall_at_k(["a", "b"], [], k=5) == 0.0
    assert recall_at_k(["a", "b"], ["a"], k=0) == 0.0

    assert reciprocal_rank(["x", "y", "a"], ["a", "b"]) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0

    # Multiple chunks from same doc ("a", "a", "a") must NOT inflate NDCG above 1.0
    assert ndcg_at_k(["a", "a", "a"], ["a", "b"], k=3) < 1.0
    assert ndcg_at_k(["a", "b", "c"], ["a", "b"], k=3) == pytest.approx(1.0)
    assert ndcg_at_k([], ["a"], k=5) == 0.0

    assert context_precision_at_k(["a", "x", "b"], ["a", "b"], k=3) == pytest.approx(
        (1.0 + 2.0 / 3.0) / 2.0
    )
    assert p95_latency_ms([]) == 0.0
    assert p95_latency_ms([10.0, 20.0, 30.0, 40.0]) >= 30.0


def test_generation_and_abstention_metrics() -> None:
    c1 = Chunk(
        chunk_id="doc1#0",
        text="PgBouncer uses transaction pooling with default_pool_size = 40 and reserve_pool_size = 10.",
        metadata=ChunkMetadata(
            doc_id="doc1",
            source_file="doc1.md",
            section_title="Pooling",
            chunk_index=0,
            char_span=(0, 88),
            word_count=12,
            strategy="fixed_256",
        ),
    )
    chunks = [RetrievedChunk(chunk=c1, score=0.9, rank=1)]

    grounded_ans = "PgBouncer uses transaction pooling with default_pool_size = 40 [doc1#0]."
    assert faithfulness_score(grounded_ans, chunks, abstained=False) == pytest.approx(1.0)
    assert citation_accuracy_score(grounded_ans, chunks, abstained=False) == pytest.approx(1.0)

    hallucinated_ans = "Quantum blockchain consensus sets timeout to 999 seconds [fake#9]."
    assert faithfulness_score(hallucinated_ans, chunks, abstained=False) == 0.0
    assert citation_accuracy_score(hallucinated_ans, chunks, abstained=False) == 0.0

    assert answer_relevancy_score(
        "What is default_pool_size?",
        grounded_ans,
        ["default_pool_size = 40", "transaction"],
        is_unanswerable=False,
        abstained=False,
    ) > 0.85

    assert answer_relevancy_score(
        "Unanswerable?",
        "Insufficient context: no evidence.",
        [],
        is_unanswerable=True,
        abstained=True,
    ) == 1.0

    summary = abstention_summary([(True, True), (False, False), (False, True), (True, False)])
    assert summary["abstention_accuracy"] == pytest.approx(0.5)
    assert summary["unanswerable_recall"] == pytest.approx(0.5)
    assert summary["false_abstention_rate"] == pytest.approx(0.5)
    assert summary["hallucination_rate"] == pytest.approx(0.5)
