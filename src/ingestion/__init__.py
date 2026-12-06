"""Ingestion package for corpus loading and deterministic chunking."""

from src.ingestion.chunker import chunk_corpus, chunk_document
from src.ingestion.loader import load_corpus
from src.ingestion.schemas import Chunk, ChunkMetadata, Document

__all__ = [
    "Chunk",
    "ChunkMetadata",
    "Document",
    "chunk_corpus",
    "chunk_document",
    "load_corpus",
]
