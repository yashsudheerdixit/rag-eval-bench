"""Pydantic v2 request and response schemas for the FastAPI serving layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalModeLiteral = Literal["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"]


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_profiles: list[str]
    llm_provider: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    mode: RetrievalModeLiteral = "hybrid_rrf_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunkPayload(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    section_title: str
    score: float
    rank: int
    text: str


class QueryResponse(BaseModel):
    question: str
    mode: RetrievalModeLiteral
    answer: str
    citations: list[str]
    retrieved_chunks: list[RetrievedChunkPayload]
    latency_ms: float
    abstained: bool
    provider: str
    relevance_score: float


class BenchmarksResponse(BaseModel):
    generated_at: str
    dataset_size: int
    embedding_backend: str
    provider: str
    experiments: list[dict[str, Any]]
