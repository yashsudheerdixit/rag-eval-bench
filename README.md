# HybridRAG Bench (`rag-eval-bench`)

[![CI](https://github.com/yashsudheerdixit/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/yashsudheerdixit/rag-eval-bench/actions/workflows/ci.yml)
[![Live Dashboard](https://img.shields.io/badge/Live_Demo-GitHub_Pages-2dd4bf?style=flat)](https://yashsudheerdixit.github.io/rag-eval-bench/)

**Live Interactive Explorer & Benchmark Dashboard:** https://yashsudheerdixit.github.io/rag-eval-bench/

Production-grade **Hybrid Retrieval-Augmented Generation (RAG)** pipeline combining **BM25 sparse lexical search**, **ChromaDB dense vector search**, **Reciprocal Rank Fusion (RRF)**, and **cross-feature reranking**, paired with a quantitative **automated evaluation harness**, **FastAPI serving layer**, and **interactive web UI** (`/ui` locally, GitHub Pages live).

Designed to run **100% deterministically on CPU** with zero paid API keys or multi-GB model downloads required, while supporting live LLM generation via `GEMINI_API_KEY` or `GROQ_API_KEY` and optional ONNX embeddings via `fastembed`.

---

## Architecture

```mermaid
flowchart LR
    A["Markdown Corpus<br/>(data/corpus/*.md, 18 docs)"] --> B["Modular Chunker<br/>fixed_256 vs markdown_512"]
    B --> C1["BM25 Index<br/>(rank-bm25)"]
    B --> C2["Dense Vector Index<br/>(ChromaDB + TF-IDF/SVD or FastEmbed)"]

    Q["User / Eval Query"] --> C1
    Q --> C2
    C1 -->|"Top-K Sparse"| D["Reciprocal Rank Fusion<br/>(k=60, weighted)"]
    C2 -->|"Top-K Dense"| D
    D --> E["Cross-Feature Reranker<br/>(with per-doc diversity)"]
    E --> F{"Relevance >= 0.28?"}
    F -- No --> G["Abstain: Insufficient context"]
    F -- Yes --> H["Grounded Generator<br/>Gemini -> Groq -> Extractive Fallback"]
    H --> I["Cited Answer [doc_id#chunk]"]
    I --> J["Eval Harness & FastAPI /query"]
```

---

## Measured Benchmark Results (34-Query Golden Eval Set)

Evaluated across `18` `easy`, `10` `multi_hop`, and `6` `unanswerable` queries (`data/eval_dataset.json`) using deterministic CPU retrieval (`tfidf_svd` + `ChromaDB`) and `extractive_fallback` generation (`python -m src.eval.run_benchmark`):

| Configuration | Recall@3 | Recall@5 | MRR | NDCG@5 | Context Precision | Faithfulness | Answer Relevancy | Citation Acc | Abstention Acc | p95 Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BM25 Only (Fixed 256)** | 0.946 | 1.000 | 1.000 | 0.977 | 0.969 | 1.000 | 0.739 | 1.000 | 1.000 | 2.3 |
| **Dense Vector Only (Fixed 256)** | 0.982 | 1.000 | 1.000 | 0.981 | 0.975 | 1.000 | 0.754 | 1.000 | 1.000 | 6.1 |
| **Hybrid RRF (Fixed 256)** | 0.964 | 1.000 | 1.000 | 0.983 | 0.985 | 1.000 | 0.753 | 1.000 | 1.000 | 6.4 |
| **Hybrid RRF + Rerank (Markdown 512)** | **0.982** | **1.000** | **1.000** | **0.984** | 0.938 | **1.000** | **0.777** | **1.000** | **1.000** | 12.9 |

Full generated artifacts:
- JSON trace & metric dump: [`reports/benchmark_results.json`](reports/benchmark_results.json)
- Markdown ablation & failure analysis: [`reports/benchmark_report.md`](reports/benchmark_report.md)
- Static dashboard payload: [`docs/data/benchmark_metrics.json`](docs/data/benchmark_metrics.json) (rendered by [`docs/index.html`](docs/index.html))

---

## Project Structure

```text
rag-eval-bench/
├── config/experiments.yaml       # Chunking profiles, RRF params, and 4-config eval matrix
├── data/
│   ├── corpus/                   # 18 curated Markdown docs (Cloud, SQL, ML, Security)
│   └── eval_dataset.json         # 34 golden Q&A items (easy, multi_hop, unanswerable)
├── docs/                         # Static GitHub Pages benchmark dashboard
├── reports/                      # Generated JSON & Markdown benchmark reports
├── src/
│   ├── ingestion/                # Corpus loader + fixed & section-aware Markdown chunkers
│   ├── retrieval/                # BM25, ChromaDB dense vectors, RRF fusion, reranker, indexer
│   ├── generation/               # Strict prompts, Gemini/Groq/extractive providers, abstention
│   ├── eval/                     # Retrieval/grounding metrics + 4-config benchmark runner
│   └── api/                      # FastAPI service (/health, /query, /benchmarks)
├── tests/                        # Pytest suite (chunking, RRF, abstention, metrics, API)
├── Dockerfile
├── Makefile
└── pyproject.toml
```

---

## Quickstart

### 1. Install & Build Indexes

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
python -m src.retrieval.indexer --rebuild
```

### 2. Run the 4-Config Evaluation Benchmark

```bash
python -m src.eval.run_benchmark
```

### 3. Serve the FastAPI API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Example request:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What triggers ERR_POOL_EXHAUSTED_53300 in PgBouncer?", "mode": "hybrid_rrf_rerank", "top_k": 5}'
```

Endpoints:
- `GET /health` — active indexed profiles and LLM provider status
- `POST /query` — executes retrieval (`bm25_only`, `vector_only`, `hybrid_rrf`, `hybrid_rrf_rerank`) + grounded generation with `[doc_id#chunk]` citations and abstention flag
- `GET /benchmarks` — returns latest summary metrics from `reports/benchmark_results.json`

### 4. View the Static Dashboard

Serve `docs/` locally (e.g., `python -m http.server 8080 -d docs`) or enable GitHub Pages on `/docs`.

### 5. Lint & Test

```bash
ruff check src tests
pytest tests/ -v
```

---

## Local Deterministic Mode vs. Live LLM / FastEmbed Modes

- **Default CPU/CI Mode (Zero Secrets, Zero Model Downloads):**
  - Dense retrieval uses `TfidfSvdEmbedder` (TF-IDF bigrams + `TruncatedSVD` L2-normalized vectors persisted in ChromaDB). It runs deterministically in `< 15ms` p95 on CPU.
  - Generation uses `ExtractiveFallbackProvider`, which selects high-overlap non-redundant sentences from retrieved chunks and attaches exact `[doc_id#chunk]` citations. Note that extractive synthesis is naturally bounded by verbatim sentence selection (e.g., summarizing 6 separate bullet items into 3–4 sentences scores lower on exhaustive point recall than an abstractive LLM, as reflected in the `Answer Relevancy` metric of `0.777`).
- **Live LLM Mode:** Set `GEMINI_API_KEY` or `GROQ_API_KEY` in `.env` (see `.env.example`). `GroundedGenerator` automatically upgrades to `GeminiProvider` or `GroqProvider` while preserving the same relevance abstention gate and `[doc_id#chunk]` citation validator, falling back gracefully if an API call fails.
- **Neural Embeddings Mode:** Install `pip install -e ".[embeddings]"` and set `RAG_EMBEDDING_BACKEND=fastembed` to index with `BAAI/bge-small-en-v1.5`.
