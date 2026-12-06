"""Hybrid retrieval via Reciprocal Rank Fusion (RRF) and cross-feature reranking."""

from __future__ import annotations

import os
import time
from typing import Literal

from pydantic import BaseModel

from src.retrieval.bm25_index import BM25Index, RetrievedChunk
from src.retrieval.tokenizer import extract_identifiers, tokenize
from src.retrieval.vector_index import VectorIndex

RetrievalMode = Literal["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"]


def reciprocal_rank_fusion(
    bm25_results: list[RetrievedChunk],
    vector_results: list[RetrievedChunk],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Fuse sparse BM25 and dense vector rankings using weighted Reciprocal Rank Fusion.

    RRF score for chunk d:
        score(d) = sum_{r in {bm25, vector}} weight_r / (rrf_k + rank_r(d))
    where rank_r(d) is 1-indexed.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if top_k <= 0:
        return []

    fused: dict[str, RetrievedChunk] = {}

    for item in bm25_results:
        cid = item.chunk.chunk_id
        contrib = bm25_weight / (rrf_k + item.rank)
        fused[cid] = RetrievedChunk(
            chunk=item.chunk,
            score=contrib,
            rank=0,
            bm25_rank=item.rank,
            bm25_score=item.bm25_score,
            rrf_score=contrib,
        )

    for item in vector_results:
        cid = item.chunk.chunk_id
        contrib = vector_weight / (rrf_k + item.rank)
        if cid in fused:
            existing = fused[cid]
            new_score = (existing.rrf_score or 0.0) + contrib
            existing.vector_rank = item.rank
            existing.vector_score = item.vector_score
            existing.rrf_score = new_score
            existing.score = new_score
        else:
            fused[cid] = RetrievedChunk(
                chunk=item.chunk,
                score=contrib,
                rank=0,
                vector_rank=item.rank,
                vector_score=item.vector_score,
                rrf_score=contrib,
            )

    ranked = sorted(
        fused.values(),
        key=lambda x: (-x.score, x.chunk.chunk_id),
    )[:top_k]

    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    return ranked


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


class CrossFeatureReranker:
    """Deterministic CPU reranker combining RRF prior with lexical-semantic overlap features.

    Supports an optional CrossEncoder backend when `RAG_RERANKER_BACKEND=cross_encoder`
    and `sentence-transformers` is installed; defaults to zero-download cross-feature scoring.
    """

    def __init__(self, backend: str | None = None) -> None:
        self.backend = backend or os.getenv("RAG_RERANKER_BACKEND", "cross_feature")
        self._cross_encoder = None
        if self.backend == "cross_encoder":
            try:
                from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

                self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except ImportError:
                self.backend = "cross_feature"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score and re-order candidate chunks for the given query."""
        if not candidates or top_k <= 0:
            return []

        if self._cross_encoder is not None:
            pairs = [(query, c.chunk.text) for c in candidates]
            ce_scores = self._cross_encoder.predict(pairs)
            rescored: list[RetrievedChunk] = []
            for item, raw_score in zip(candidates, ce_scores, strict=False):
                updated = item.model_copy(deep=True)
                updated.rerank_score = float(raw_score)
                updated.score = float(raw_score)
                rescored.append(updated)
            rescored.sort(key=lambda x: (-x.score, x.chunk.chunk_id))
            for idx, item in enumerate(rescored[:top_k], start=1):
                item.rank = idx
            return rescored[:top_k]

        query_tokens = tokenize(query)
        unique_q_tokens = set(query_tokens)
        q_bigrams = _bigrams(query_tokens)
        q_ids = extract_identifiers(query)

        max_rrf = max((c.rrf_score or c.score for c in candidates), default=1.0) or 1.0

        rescored = []
        for item in candidates:
            chunk = item.chunk
            chunk_tokens = tokenize(chunk.text)
            section_tokens = set(tokenize(chunk.metadata.section_title))
            all_chunk_tokens = set(chunk_tokens) | section_tokens
            chunk_bigrams = _bigrams(chunk_tokens)
            chunk_ids = extract_identifiers(f"{chunk.metadata.section_title} {chunk.text}")

            norm_rrf = (item.rrf_score or item.score) / max_rrf

            token_cov = (
                len(unique_q_tokens & all_chunk_tokens) / len(unique_q_tokens)
                if unique_q_tokens
                else 0.0
            )
            bigram_cov = (
                len(q_bigrams & chunk_bigrams) / len(q_bigrams)
                if q_bigrams
                else 0.0
            )
            section_align = (
                len(unique_q_tokens & section_tokens) / len(unique_q_tokens)
                if unique_q_tokens
                else 0.0
            )
            id_match = len(q_ids & chunk_ids) / len(q_ids) if q_ids else token_cov
            vec_sim = item.vector_score if item.vector_score is not None else 0.0

            combined = (
                0.42 * norm_rrf
                + 0.24 * token_cov
                + 0.14 * bigram_cov
                + 0.10 * section_align
                + 0.06 * id_match
                + 0.04 * vec_sim
            )

            updated = item.model_copy(deep=True)
            updated.rerank_score = round(float(combined), 6)
            updated.score = round(float(combined), 6)
            rescored.append(updated)

        rescored.sort(key=lambda x: (-x.score, x.chunk.chunk_id))

        # Greedy selection with mild per-document diminishing factor so one document
        # cannot monopolize all top-k slots and crowd out multi-hop evidence.
        remaining = list(rescored)
        selected: list[RetrievedChunk] = []
        doc_counts: dict[str, int] = {}

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_adj = -1.0
            for idx, cand in enumerate(remaining):
                seen = doc_counts.get(cand.chunk.metadata.doc_id, 0)
                adj = cand.score * (0.92**seen)
                if adj > best_adj:
                    best_adj = adj
                    best_idx = idx

            chosen = remaining.pop(best_idx)
            doc_id = chosen.chunk.metadata.doc_id
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            chosen.rank = len(selected) + 1
            selected.append(chosen)

        return selected


class RetrievalResult(BaseModel):
    chunks: list[RetrievedChunk]
    latency_ms: float
    mode: RetrievalMode


class HybridRetriever:
    """Unified retriever supporting BM25, Dense Vector, RRF, and RRF+Rerank modes."""

    def __init__(
        self,
        bm25_index: BM25Index,
        vector_index: VectorIndex,
        reranker: CrossFeatureReranker | None = None,
    ) -> None:
        self.bm25_index = bm25_index
        self.vector_index = vector_index
        self.reranker = reranker or CrossFeatureReranker()

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        top_k: int = 5,
        candidate_k: int = 12,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> RetrievalResult:
        """Execute retrieval according to the requested mode and measure latency."""
        t0 = time.perf_counter()

        if mode == "bm25_only":
            chunks = self.bm25_index.search(query, top_k=top_k)
        elif mode == "vector_only":
            chunks = self.vector_index.search(query, top_k=top_k)
        elif mode == "hybrid_rrf":
            pool_k = max(top_k, candidate_k)
            bm25_hits = self.bm25_index.search(query, top_k=pool_k)
            vec_hits = self.vector_index.search(query, top_k=pool_k)
            chunks = reciprocal_rank_fusion(
                bm25_hits,
                vec_hits,
                rrf_k=rrf_k,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
                top_k=top_k,
            )
        elif mode == "hybrid_rrf_rerank":
            pool_k = max(top_k * 2, candidate_k)
            bm25_hits = self.bm25_index.search(query, top_k=pool_k)
            vec_hits = self.vector_index.search(query, top_k=pool_k)
            fused = reciprocal_rank_fusion(
                bm25_hits,
                vec_hits,
                rrf_k=rrf_k,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
                top_k=pool_k,
            )
            chunks = self.reranker.rerank(query, fused, top_k=top_k)
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            chunks=chunks,
            latency_ms=round(elapsed_ms, 3),
            mode=mode,
        )
