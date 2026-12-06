"""Centralized configuration loading for experiments, paths, and runtime env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class IndexProfileConfig(BaseModel):
    strategy: Literal["fixed", "markdown"] = "fixed"
    chunk_size: int = Field(default=256, ge=32, le=4096)
    chunk_overlap: int = Field(default=32, ge=0, le=1024)


class ExperimentConfig(BaseModel):
    name: str
    label: str
    mode: Literal["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"]
    index_profile: str
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=12, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=500)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    vector_weight: float = Field(default=1.0, ge=0.0)


class EmbeddingConfig(BaseModel):
    backend: Literal["tfidf_svd", "fastembed"] = "tfidf_svd"
    svd_components: int = Field(default=128, ge=16, le=1024)
    fastembed_model: str = "BAAI/bge-small-en-v1.5"


class GenerationConfig(BaseModel):
    abstention_threshold: float = Field(default=0.28, ge=0.0, le=1.0)
    max_context_chunks: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class AppConfig(BaseModel):
    corpus_dir: Path = Path("data/corpus")
    eval_dataset_path: Path = Path("data/eval_dataset.json")
    index_root_dir: Path = Path("data/indexes")
    reports_dir: Path = Path("reports")
    dashboard_data_path: Path = Path("docs/data/benchmark_metrics.json")
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    index_profiles: dict[str, IndexProfileConfig] = Field(default_factory=dict)
    experiments: list[ExperimentConfig] = Field(default_factory=list)

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


@lru_cache(maxsize=4)
def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML experiment configuration and apply environment variable overrides."""
    raw_path = config_path or os.getenv("RAG_CONFIG_PATH", "config/experiments.yaml")
    resolved = Path(raw_path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved

    if resolved.exists():
        with resolved.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    else:
        data = {}

    cfg = AppConfig.model_validate(data)

    if (env_backend := os.getenv("RAG_EMBEDDING_BACKEND")) in ("tfidf_svd", "fastembed"):
        cfg.embedding.backend = env_backend  # type: ignore[assignment]
    if env_fastembed := os.getenv("RAG_FASTEMBED_MODEL"):
        cfg.embedding.fastembed_model = env_fastembed
    if env_index_dir := os.getenv("RAG_INDEX_DIR"):
        cfg.index_root_dir = Path(env_index_dir)
    if env_reports_dir := os.getenv("RAG_REPORTS_DIR"):
        cfg.reports_dir = Path(env_reports_dir)

    return cfg
