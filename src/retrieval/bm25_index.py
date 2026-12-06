"""Sparse lexical retrieval index backed by rank-bm25."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from src.ingestion.schemas import Chunk
from src.retrieval.tokenizer import tokenize


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    bm25_rank: int | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class BM25Index:
    """Persistent BM25Okapi index over document chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._chunk_by_id = {c.chunk_id: c for c in chunks}
        self._corpus_tokens = [
            tokenize(f"{c.metadata.section_title} {c.text}") for c in chunks
        ]
        self._bm25 = BM25Okapi(self._corpus_tokens) if chunks else None

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by BM25 score."""
        if not self.chunks or self._bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (-float(scores[i]), self.chunks[i].chunk_id),
        )[:top_k]

        results: list[RetrievedChunk] = []
        for rank_idx, doc_idx in enumerate(ranked_indices, start=1):
            score = float(scores[doc_idx])
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[doc_idx],
                    score=score,
                    rank=rank_idx,
                    bm25_rank=rank_idx,
                    bm25_score=score,
                )
            )
        return results

    def save(self, index_dir: Path) -> None:
        """Persist canonical chunk list alongside BM25 index metadata."""
        index_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = index_dir / "chunks.json"
        payload = [chunk.model_dump(mode="json") for chunk in self.chunks]
        chunks_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path) -> BM25Index:
        """Load chunks and reconstruct deterministic BM25 index."""
        chunks_path = index_dir / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        raw_items = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in raw_items]
        return cls(chunks)
