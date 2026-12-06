"""Dense vector index persisted in ChromaDB with zero-download CPU fallback embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import chromadb
import joblib
import numpy as np
from chromadb.config import Settings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from src.config import EmbeddingConfig
from src.ingestion.schemas import Chunk, ChunkMetadata
from src.retrieval.bm25_index import RetrievedChunk


class DenseEmbedder(Protocol):
    """Protocol for dense text embedders."""

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...


class TfidfSvdEmbedder:
    """Deterministic, zero-download CPU dense embedder (TF-IDF + TruncatedSVD + L2 norm).

    Captures subword and n-gram co-occurrence structure in a dense unit-norm space,
    allowing cosine-similarity ChromaDB indexing without external model downloads.
    """

    def __init__(self, svd_components: int = 128) -> None:
        self.svd_components = svd_components
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=12000,
            token_pattern=r"(?u)\b[A-Za-z0-9_./:-]{2,}\b",
        )
        self._pipeline = None

    def fit(self, texts: list[str]) -> None:
        if not texts:
            raise ValueError("Cannot fit embedder on empty corpus.")
        tfidf_matrix = self._vectorizer.fit_transform(texts)
        n_samples, n_features = tfidf_matrix.shape
        n_comp = max(2, min(self.svd_components, n_samples - 1, n_features - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self._pipeline = make_pipeline(svd, Normalizer(copy=False))
        self._pipeline.fit(tfidf_matrix)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._pipeline is None:
            raise RuntimeError("TfidfSvdEmbedder must be fitted before embedding.")
        matrix = self._vectorizer.transform(texts)
        vectors = self._pipeline.transform(matrix)
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


class FastEmbedWrapper:
    """Optional lightweight ONNX dense embedder via fastembed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "fastembed is not installed. Install with `pip install -e .[embeddings]` "
                "or use RAG_EMBEDDING_BACKEND=tfidf_svd."
            ) from exc
        self._model = TextEmbedding(model_name=model_name)

    def fit(self, texts: list[str]) -> None:
        _ = texts

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        return next(iter(self._model.embed([query]))).tolist()


def build_embedder(config: EmbeddingConfig) -> DenseEmbedder:
    """Instantiate the configured dense embedder."""
    if config.backend == "fastembed":
        return FastEmbedWrapper(model_name=config.fastembed_model)
    return TfidfSvdEmbedder(svd_components=config.svd_components)


class VectorIndex:
    """Persistent dense vector retrieval index backed by ChromaDB."""

    def __init__(
        self,
        index_dir: Path,
        collection_name: str,
        embedder: DenseEmbedder,
        chunks_by_id: dict[str, Chunk],
    ) -> None:
        self.index_dir = index_dir
        self.collection_name = collection_name
        self.embedder = embedder
        self.chunks_by_id = chunks_by_id
        self._chroma_dir = index_dir / "chroma"
        self._chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self._chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        index_dir: Path,
        collection_name: str,
        embedding_config: EmbeddingConfig,
    ) -> VectorIndex:
        """Fit embedder, persist vectors in ChromaDB, and save embedder state."""
        index_dir.mkdir(parents=True, exist_ok=True)
        chroma_dir = index_dir / "chroma"
        client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        existing_names = [c.name for c in client.list_collections()]
        if collection_name in existing_names:
            client.delete_collection(collection_name)

        embedder = build_embedder(embedding_config)
        texts = [f"{c.metadata.section_title}\n{c.text}" for c in chunks]
        embedder.fit(texts)
        embeddings = embedder.embed_documents(texts)

        chunks_by_id = {c.chunk_id: c for c in chunks}
        instance = cls(
            index_dir=index_dir,
            collection_name=collection_name,
            embedder=embedder,
            chunks_by_id=chunks_by_id,
        )

        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            batch_embs = embeddings[start : start + batch_size]
            instance._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=batch_embs,
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "doc_id": c.metadata.doc_id,
                        "source_file": c.metadata.source_file,
                        "section_title": c.metadata.section_title,
                        "chunk_index": c.metadata.chunk_index,
                        "char_start": c.metadata.char_span[0],
                        "char_end": c.metadata.char_span[1],
                        "word_count": c.metadata.word_count,
                        "strategy": c.metadata.strategy,
                    }
                    for c in batch
                ],
            )

        if isinstance(embedder, TfidfSvdEmbedder):
            joblib.dump(embedder, index_dir / "embedder.joblib")

        return instance

    @classmethod
    def load(
        cls,
        index_dir: Path,
        collection_name: str,
        chunks: list[Chunk],
        embedding_config: EmbeddingConfig,
    ) -> VectorIndex:
        """Load persisted ChromaDB vector index and embedder."""
        embedder_path = index_dir / "embedder.joblib"
        if embedding_config.backend == "tfidf_svd" and embedder_path.exists():
            embedder: DenseEmbedder = joblib.load(embedder_path)
        else:
            embedder = build_embedder(embedding_config)
            if isinstance(embedder, TfidfSvdEmbedder):
                embedder.fit([f"{c.metadata.section_title}\n{c.text}" for c in chunks])

        chunks_by_id = {c.chunk_id: c for c in chunks}
        return cls(
            index_dir=index_dir,
            collection_name=collection_name,
            embedder=embedder,
            chunks_by_id=chunks_by_id,
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Query ChromaDB collection using cosine similarity."""
        count = self._collection.count()
        if count == 0 or top_k <= 0:
            return []

        n_results = min(top_k, count)
        query_emb = self.embedder.embed_query(query)
        response = self._collection.query(
            query_embeddings=[query_emb],
            n_results=n_results,
            include=["distances", "documents", "metadatas"],
        )

        ids = response.get("ids", [[]])[0]
        distances = response.get("distances", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]

        results: list[RetrievedChunk] = []
        for rank_idx, (chunk_id, dist, doc_text, meta) in enumerate(
            zip(ids, distances, documents, metadatas, strict=False),
            start=1,
        ):
            # Convert cosine distance [0, 2] to similarity [-1, 1]
            similarity = max(0.0, 1.0 - float(dist))
            chunk = self.chunks_by_id.get(chunk_id)
            if chunk is None and meta is not None:
                chunk = Chunk(
                    chunk_id=chunk_id,
                    text=doc_text or "",
                    metadata=ChunkMetadata(
                        doc_id=str(meta["doc_id"]),
                        source_file=str(meta["source_file"]),
                        section_title=str(meta["section_title"]),
                        chunk_index=int(meta["chunk_index"]),
                        char_span=(int(meta["char_start"]), int(meta["char_end"])),
                        word_count=int(meta["word_count"]),
                        strategy=str(meta["strategy"]),
                    ),
                )
            if chunk is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=similarity,
                    rank=rank_idx,
                    vector_rank=rank_idx,
                    vector_score=similarity,
                )
            )
        return results
