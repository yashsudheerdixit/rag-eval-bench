"""Pydantic schemas for ingested documents and chunks."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str
    source_file: str
    title: str
    content: str


class ChunkMetadata(BaseModel):
    doc_id: str
    source_file: str
    section_title: str
    chunk_index: int = Field(ge=0)
    char_span: tuple[int, int]
    word_count: int = Field(ge=0)
    strategy: str


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata
