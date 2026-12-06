"""FastAPI serving layer for hybrid RAG queries and benchmark reporting."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.api.schemas import (
    BenchmarksResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunkPayload,
)
from src.config import PROJECT_ROOT, AppConfig, load_config
from src.generation.engine import GroundedGenerator
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.indexer import build_all_indexes


class ServiceState:
    """Holds initialized retrievers and generator for serving."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        self.retrievers: dict[str, HybridRetriever] = {}
        self.generator = GroundedGenerator(
            abstention_threshold=self.config.generation.abstention_threshold,
            temperature=self.config.generation.temperature,
        )

    def ensure_loaded(self) -> None:
        if not self.retrievers:
            self.retrievers = build_all_indexes(self.config, rebuild=False)

    def get_retriever_for_mode(self, mode: str) -> HybridRetriever:
        self.ensure_loaded()
        for exp in self.config.experiments:
            if exp.mode == mode and exp.index_profile in self.retrievers:
                return self.retrievers[exp.index_profile]
        # Default fallback to markdown_512 or first available profile
        if "markdown_512" in self.retrievers:
            return self.retrievers["markdown_512"]
        return next(iter(self.retrievers.values()))


_state: ServiceState | None = None


def get_state() -> ServiceState:
    global _state
    if _state is None:
        _state = ServiceState()
    _state.ensure_loaded()
    return _state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_state()
    yield


app = FastAPI(
    title="rag-eval-bench API",
    description="Hybrid RAG pipeline (BM25 + Dense Vector + RRF + Reranking) with grounded citations.",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    state = get_state()
    return HealthResponse(
        status="ok",
        version=__version__,
        indexed_profiles=sorted(state.retrievers.keys()),
        llm_provider=state.generator.provider.name,
    )


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    state = get_state()
    retriever = state.get_retriever_for_mode(payload.mode)

    ret_res = retriever.retrieve(
        query=payload.question,
        mode=payload.mode,
        top_k=payload.top_k,
    )
    gen_res = state.generator.generate(
        question=payload.question,
        chunks=ret_res.chunks,
    )

    total_latency = round(ret_res.latency_ms + gen_res.latency_ms, 3)
    chunks_out = [
        RetrievedChunkPayload(
            chunk_id=item.chunk.chunk_id,
            doc_id=item.chunk.metadata.doc_id,
            source_file=item.chunk.metadata.source_file,
            section_title=item.chunk.metadata.section_title,
            score=round(item.score, 4),
            rank=item.rank,
            text=item.chunk.text,
        )
        for item in ret_res.chunks
    ]

    return QueryResponse(
        question=payload.question,
        mode=payload.mode,
        answer=gen_res.answer,
        citations=gen_res.citations,
        retrieved_chunks=chunks_out,
        latency_ms=total_latency,
        abstained=gen_res.abstained,
        provider=gen_res.provider,
        relevance_score=gen_res.relevance_score,
    )


@app.get("/benchmarks", response_model=BenchmarksResponse)
def get_benchmarks() -> BenchmarksResponse:
    state = get_state()
    report_path = state.config.resolve_path(state.config.reports_dir) / "benchmark_results.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not found. Run `python -m src.eval.run_benchmark` first.",
        )

    raw: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    compact_experiments = [
        {
            "name": exp["name"],
            "label": exp["label"],
            "mode": exp["mode"],
            "index_profile": exp["index_profile"],
            "summary": exp["summary"],
            "by_difficulty": exp["by_difficulty"],
        }
        for exp in raw.get("experiments", [])
    ]
    return BenchmarksResponse(
        generated_at=raw["generated_at"],
        dataset_size=raw["dataset_size"],
        embedding_backend=raw["embedding_backend"],
        provider=raw["provider"],
        experiments=compact_experiments,
    )


_docs_dir = PROJECT_ROOT / "docs"
if _docs_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(_docs_dir), html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui/")
