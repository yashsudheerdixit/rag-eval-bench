"""Index builder and loader for configured chunking profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import AppConfig, load_config
from src.ingestion.chunker import chunk_corpus
from src.ingestion.loader import load_corpus
from src.retrieval.bm25_index import BM25Index
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_index import VectorIndex


def build_profile_index(
    config: AppConfig,
    profile_name: str,
    rebuild: bool = False,
) -> HybridRetriever:
    """Build or load BM25 and ChromaDB vector indexes for a named index profile."""
    if profile_name not in config.index_profiles:
        raise KeyError(f"Unknown index profile: {profile_name}")

    profile = config.index_profiles[profile_name]
    index_dir = config.resolve_path(config.index_root_dir) / profile_name
    chunks_file = index_dir / "chunks.json"

    if not rebuild and chunks_file.exists() and (index_dir / "chroma").exists():
        bm25_index = BM25Index.load(index_dir)
        vector_index = VectorIndex.load(
            index_dir=index_dir,
            collection_name=f"chunks_{profile_name}",
            chunks=bm25_index.chunks,
            embedding_config=config.embedding,
        )
        return HybridRetriever(bm25_index=bm25_index, vector_index=vector_index)

    corpus_dir = config.resolve_path(config.corpus_dir)
    documents = load_corpus(corpus_dir)
    chunks = chunk_corpus(
        documents,
        strategy=profile.strategy,
        chunk_size=profile.chunk_size,
        chunk_overlap=profile.chunk_overlap,
    )

    bm25_index = BM25Index(chunks)
    bm25_index.save(index_dir)

    vector_index = VectorIndex.build(
        chunks=chunks,
        index_dir=index_dir,
        collection_name=f"chunks_{profile_name}",
        embedding_config=config.embedding,
    )
    return HybridRetriever(bm25_index=bm25_index, vector_index=vector_index)


def build_all_indexes(config: AppConfig | None = None, rebuild: bool = False) -> dict[str, HybridRetriever]:
    """Build or load indexes for every profile defined in experiments.yaml."""
    cfg = config or load_config()
    retrievers: dict[str, HybridRetriever] = {}
    for profile_name in cfg.index_profiles:
        retrievers[profile_name] = build_profile_index(cfg, profile_name, rebuild=rebuild)
    return retrievers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build hybrid RAG indexes from Markdown corpus.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to experiments.yaml (defaults to config/experiments.yaml).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of all indexes even if persisted files exist.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    retrievers = build_all_indexes(cfg, rebuild=args.rebuild)
    for name, retriever in retrievers.items():
        print(f"[index] {name}: {len(retriever.bm25_index.chunks)} chunks indexed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
