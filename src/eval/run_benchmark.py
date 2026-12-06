"""Automated 4-config RAG evaluation benchmark runner and report generator."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.config import AppConfig, ExperimentConfig, load_config
from src.eval.metrics import (
    abstention_summary,
    answer_relevancy_score,
    citation_accuracy_score,
    context_precision_at_k,
    faithfulness_score,
    ndcg_at_k,
    p95_latency_ms,
    recall_at_k,
    reciprocal_rank,
)
from src.generation.engine import GroundedGenerator
from src.retrieval.indexer import build_profile_index


class EvalItem(BaseModel):
    id: str
    question: str
    expected_doc_ids: list[str]
    expected_answer_points: list[str]
    difficulty: str
    is_unanswerable: bool


def load_eval_dataset(path: Path) -> list[EvalItem]:
    """Load golden evaluation dataset JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalItem.model_validate(item) for item in raw]


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def evaluate_experiment(
    exp: ExperimentConfig,
    retriever: Any,
    generator: GroundedGenerator,
    eval_items: list[EvalItem],
) -> dict[str, Any]:
    """Run retrieval + grounded generation + metrics for a single experiment config."""
    recall3_list: list[float] = []
    recall5_list: list[float] = []
    mrr_list: list[float] = []
    ndcg5_list: list[float] = []
    ctx_prec_list: list[float] = []
    faith_list: list[float] = []
    relevancy_list: list[float] = []
    citation_acc_list: list[float] = []
    latencies_ms: list[float] = []
    abstention_pairs: list[tuple[bool, bool]] = []

    by_difficulty: dict[str, dict[str, list[float]]] = {
        "easy": {"recall5": [], "mrr": [], "faithfulness": [], "relevancy": []},
        "multi_hop": {"recall5": [], "mrr": [], "faithfulness": [], "relevancy": []},
        "unanswerable": {"abstention_correct": [], "faithfulness": []},
    }

    traces: list[dict[str, Any]] = []

    for item in eval_items:
        ret_res = retriever.retrieve(
            query=item.question,
            mode=exp.mode,
            top_k=exp.top_k,
            candidate_k=exp.candidate_k,
            rrf_k=exp.rrf_k,
            bm25_weight=exp.bm25_weight,
            vector_weight=exp.vector_weight,
        )
        gen_res = generator.generate(question=item.question, chunks=ret_res.chunks)
        total_latency = round(ret_res.latency_ms + gen_res.latency_ms, 3)
        latencies_ms.append(total_latency)

        retrieved_doc_ids = [c.chunk.metadata.doc_id for c in ret_res.chunks]

        faith = faithfulness_score(
            gen_res.answer, ret_res.chunks, abstained=gen_res.abstained
        )
        relevancy = answer_relevancy_score(
            question=item.question,
            answer=gen_res.answer,
            expected_answer_points=item.expected_answer_points,
            is_unanswerable=item.is_unanswerable,
            abstained=gen_res.abstained,
        )
        cit_acc = citation_accuracy_score(
            gen_res.answer, ret_res.chunks, abstained=gen_res.abstained
        )

        faith_list.append(faith)
        relevancy_list.append(relevancy)
        citation_acc_list.append(cit_acc)
        abstention_pairs.append((gen_res.abstained, item.is_unanswerable))

        r3 = None
        r5 = None
        rr = None
        n5 = None
        c_prec = None

        if not item.is_unanswerable:
            r3 = recall_at_k(retrieved_doc_ids, item.expected_doc_ids, k=3)
            r5 = recall_at_k(retrieved_doc_ids, item.expected_doc_ids, k=5)
            rr = reciprocal_rank(retrieved_doc_ids, item.expected_doc_ids)
            n5 = ndcg_at_k(retrieved_doc_ids, item.expected_doc_ids, k=5)
            c_prec = context_precision_at_k(retrieved_doc_ids, item.expected_doc_ids, k=5)

            recall3_list.append(r3)
            recall5_list.append(r5)
            mrr_list.append(rr)
            ndcg5_list.append(n5)
            ctx_prec_list.append(c_prec)

            diff_bucket = by_difficulty.get(item.difficulty)
            if diff_bucket is not None:
                diff_bucket["recall5"].append(r5)
                diff_bucket["mrr"].append(rr)
                diff_bucket["faithfulness"].append(faith)
                diff_bucket["relevancy"].append(relevancy)
        else:
            by_difficulty["unanswerable"]["abstention_correct"].append(
                1.0 if gen_res.abstained else 0.0
            )
            by_difficulty["unanswerable"]["faithfulness"].append(faith)

        traces.append(
            {
                "id": item.id,
                "question": item.question,
                "difficulty": item.difficulty,
                "is_unanswerable": item.is_unanswerable,
                "expected_doc_ids": item.expected_doc_ids,
                "retrieved_doc_ids": retrieved_doc_ids,
                "retrieved_chunk_ids": [c.chunk.chunk_id for c in ret_res.chunks],
                "retrieved_snippets": [
                    {
                        "chunk_id": c.chunk.chunk_id,
                        "doc_id": c.chunk.metadata.doc_id,
                        "section_title": c.chunk.metadata.section_title,
                        "score": round(c.score, 4),
                        "text_preview": c.chunk.text[:220],
                    }
                    for c in ret_res.chunks[:3]
                ],
                "answer": gen_res.answer,
                "citations": gen_res.citations,
                "abstained": gen_res.abstained,
                "relevance_score": gen_res.relevance_score,
                "latency_ms": total_latency,
                "metrics": {
                    "recall_at_3": round(r3, 4) if r3 is not None else None,
                    "recall_at_5": round(r5, 4) if r5 is not None else None,
                    "mrr": round(rr, 4) if rr is not None else None,
                    "ndcg_at_5": round(n5, 4) if n5 is not None else None,
                    "context_precision": round(c_prec, 4) if c_prec is not None else None,
                    "faithfulness": round(faith, 4),
                    "answer_relevancy": round(relevancy, 4),
                    "citation_accuracy": round(cit_acc, 4),
                },
            }
        )

    abst_metrics = abstention_summary(abstention_pairs)
    summary = {
        "recall_at_3": _mean(recall3_list),
        "recall_at_5": _mean(recall5_list),
        "mrr": _mean(mrr_list),
        "ndcg_at_5": _mean(ndcg5_list),
        "context_precision": _mean(ctx_prec_list),
        "faithfulness": _mean(faith_list),
        "answer_relevancy": _mean(relevancy_list),
        "citation_accuracy": _mean(citation_acc_list),
        "abstention_accuracy": abst_metrics["abstention_accuracy"],
        "unanswerable_recall": abst_metrics["unanswerable_recall"],
        "false_abstention_rate": abst_metrics["false_abstention_rate"],
        "hallucination_rate": abst_metrics["hallucination_rate"],
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(p95_latency_ms(latencies_ms), 2),
    }

    difficulty_summary = {
        "easy": {
            "count": len(by_difficulty["easy"]["recall5"]),
            "recall_at_5": _mean(by_difficulty["easy"]["recall5"]),
            "mrr": _mean(by_difficulty["easy"]["mrr"]),
            "faithfulness": _mean(by_difficulty["easy"]["faithfulness"]),
            "answer_relevancy": _mean(by_difficulty["easy"]["relevancy"]),
        },
        "multi_hop": {
            "count": len(by_difficulty["multi_hop"]["recall5"]),
            "recall_at_5": _mean(by_difficulty["multi_hop"]["recall5"]),
            "mrr": _mean(by_difficulty["multi_hop"]["mrr"]),
            "faithfulness": _mean(by_difficulty["multi_hop"]["faithfulness"]),
            "answer_relevancy": _mean(by_difficulty["multi_hop"]["relevancy"]),
        },
        "unanswerable": {
            "count": len(by_difficulty["unanswerable"]["abstention_correct"]),
            "abstention_accuracy": _mean(by_difficulty["unanswerable"]["abstention_correct"]),
            "faithfulness": _mean(by_difficulty["unanswerable"]["faithfulness"]),
        },
    }

    # Identify worst-performing traces for automated failure analysis
    def _trace_rank_key(t: dict[str, Any]) -> tuple[float, float]:
        m = t["metrics"]
        if t["is_unanswerable"]:
            return (1.0 if t["abstained"] else 0.0, m["faithfulness"])
        return (m["recall_at_5"] or 0.0, m["answer_relevancy"])

    worst_traces = sorted(traces, key=_trace_rank_key)[:5]

    return {
        "name": exp.name,
        "label": exp.label,
        "mode": exp.mode,
        "index_profile": exp.index_profile,
        "top_k": exp.top_k,
        "provider": generator.provider.name,
        "summary": summary,
        "by_difficulty": difficulty_summary,
        "worst_traces": worst_traces,
        "traces": traces,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    """Render human-readable Markdown benchmark report with ablation table and failure analysis."""
    exps = results["experiments"]
    lines: list[str] = [
        "# RAG-Eval-Bench: Automated Ablation Benchmark Report",
        "",
        f"- **Generated (UTC):** `{results['generated_at']}`",
        f"- **Dataset:** `{results['dataset_size']}` queries "
        f"({results['difficulty_counts'].get('easy', 0)} easy, "
        f"{results['difficulty_counts'].get('multi_hop', 0)} multi-hop, "
        f"{results['difficulty_counts'].get('unanswerable', 0)} unanswerable)",
        f"- **Embedding Backend:** `{results['embedding_backend']}`",
        f"- **Generation Provider:** `{results['provider']}`",
        "",
        "## 1. End-to-End Configuration Ablation Matrix",
        "",
        "| Experiment | Recall@3 | Recall@5 | MRR | NDCG@5 | Ctx Prec | Faithfulness | Relevancy | Cit Acc | Abstain Acc | p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for exp in exps:
        s = exp["summary"]
        lines.append(
            f"| {exp['label']} | {s['recall_at_3']:.3f} | {s['recall_at_5']:.3f} | "
            f"{s['mrr']:.3f} | {s['ndcg_at_5']:.3f} | {s['context_precision']:.3f} | "
            f"{s['faithfulness']:.3f} | {s['answer_relevancy']:.3f} | "
            f"{s['citation_accuracy']:.3f} | {s['abstention_accuracy']:.3f} | {s['p95_latency_ms']:.1f} |"
        )

    baseline = exps[0]["summary"]
    best = exps[-1]["summary"]
    lines.extend(
        [
            "",
            "## 2. Delta Summary (Best Hybrid+Rerank vs. BM25 Baseline)",
            "",
            f"- **Recall@5:** `{baseline['recall_at_5']:.3f}` -> `{best['recall_at_5']:.3f}` "
            f"(`{best['recall_at_5'] - baseline['recall_at_5']:+.3f}`)",
            f"- **MRR:** `{baseline['mrr']:.3f}` -> `{best['mrr']:.3f}` "
            f"(`{best['mrr'] - baseline['mrr']:+.3f}`)",
            f"- **NDCG@5:** `{baseline['ndcg_at_5']:.3f}` -> `{best['ndcg_at_5']:.3f}` "
            f"(`{best['ndcg_at_5'] - baseline['ndcg_at_5']:+.3f}`)",
            f"- **Answer Relevancy:** `{baseline['answer_relevancy']:.3f}` -> `{best['answer_relevancy']:.3f}` "
            f"(`{best['answer_relevancy'] - baseline['answer_relevancy']:+.3f}`)",
            "",
            "## 3. Difficulty Breakdown (Easy vs. Multi-Hop vs. Unanswerable)",
            "",
            "| Experiment | Easy Recall@5 | Easy MRR | Multi-Hop Recall@5 | Multi-Hop MRR | Unanswerable Abstention |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for exp in exps:
        d = exp["by_difficulty"]
        lines.append(
            f"| {exp['label']} | {d['easy']['recall_at_5']:.3f} | {d['easy']['mrr']:.3f} | "
            f"{d['multi_hop']['recall_at_5']:.3f} | {d['multi_hop']['mrr']:.3f} | "
            f"{d['unanswerable']['abstention_accuracy']:.3f} |"
        )

    best_exp = exps[-1]
    lines.extend(
        [
            "",
            f"## 4. Failure & Edge-Case Analysis (`{best_exp['name']}`)",
            "",
        ]
    )
    for trace in best_exp["worst_traces"]:
        m = trace["metrics"]
        lines.append(
            f"- **`{trace['id']}` ({trace['difficulty']})**: {trace['question']}\n"
            f"  - Expected: `{trace['expected_doc_ids']}` | Retrieved: `{trace['retrieved_doc_ids']}`\n"
            f"  - Recall@5: `{m['recall_at_5']}` | Relevancy: `{m['answer_relevancy']}` | "
            f"Abstained: `{trace['abstained']}` (Relevance: `{trace['relevance_score']}`)"
        )

    lines.append("")
    return "\n".join(lines)


def build_dashboard_payload(results: dict[str, Any]) -> dict[str, Any]:
    """Export dashboard JSON payload with full per-mode traces and summary metrics."""
    best_exp = results["experiments"][-1]
    sample_traces: list[dict[str, Any]] = []
    for diff in ("easy", "multi_hop", "unanswerable"):
        matching = [t for t in best_exp["traces"] if t["difficulty"] == diff]
        sample_traces.extend(matching[:3])

    traces_by_mode = {
        exp["mode"]: exp["traces"]
        for exp in results["experiments"]
    }

    return {
        "project_title": "HybridRAG Bench",
        "repo_name": "rag-eval-bench",
        "generated_at": results["generated_at"],
        "dataset_size": results["dataset_size"],
        "difficulty_counts": results["difficulty_counts"],
        "embedding_backend": results["embedding_backend"],
        "provider": results["provider"],
        "experiments": [
            {
                "name": exp["name"],
                "label": exp["label"],
                "mode": exp["mode"],
                "index_profile": exp["index_profile"],
                "summary": exp["summary"],
                "by_difficulty": exp["by_difficulty"],
                "worst_traces": exp["worst_traces"],
            }
            for exp in results["experiments"]
        ],
        "sample_traces": sample_traces,
        "traces_by_mode": traces_by_mode,
    }


def run_benchmark(
    config: AppConfig | None = None,
    rebuild_indexes: bool = False,
) -> dict[str, Any]:
    """Execute the full benchmark suite and write JSON/Markdown/dashboard outputs."""
    cfg = config or load_config()
    eval_items = load_eval_dataset(cfg.resolve_path(cfg.eval_dataset_path))

    difficulty_counts = {
        "easy": sum(1 for i in eval_items if i.difficulty == "easy"),
        "multi_hop": sum(1 for i in eval_items if i.difficulty == "multi_hop"),
        "unanswerable": sum(1 for i in eval_items if i.difficulty == "unanswerable"),
    }

    generator = GroundedGenerator(
        abstention_threshold=cfg.generation.abstention_threshold,
        temperature=cfg.generation.temperature,
    )

    retrievers: dict[str, Any] = {}
    experiment_results: list[dict[str, Any]] = []
    for exp in cfg.experiments:
        if exp.index_profile not in retrievers:
            retrievers[exp.index_profile] = build_profile_index(
                cfg, exp.index_profile, rebuild=rebuild_indexes
            )
        res = evaluate_experiment(
            exp=exp,
            retriever=retrievers[exp.index_profile],
            generator=generator,
            eval_items=eval_items,
        )
        experiment_results.append(res)

    results = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_size": len(eval_items),
        "difficulty_counts": difficulty_counts,
        "embedding_backend": cfg.embedding.backend,
        "provider": generator.provider.name,
        "experiments": experiment_results,
    }

    reports_dir = cfg.resolve_path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (reports_dir / "benchmark_report.md").write_text(
        render_markdown_report(results), encoding="utf-8"
    )

    dashboard_path = cfg.resolve_path(cfg.dashboard_data_path)
    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_path.write_text(
        json.dumps(build_dashboard_payload(results), indent=2), encoding="utf-8"
    )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 4-config Hybrid RAG evaluation benchmark.")
    parser.add_argument("--config", type=Path, default=None, help="Path to experiments.yaml")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild indexes before running benchmark.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    results = run_benchmark(cfg, rebuild_indexes=args.rebuild)
    print(f"Benchmark complete ({results['dataset_size']} queries, provider={results['provider']}):")
    for exp in results["experiments"]:
        s = exp["summary"]
        print(
            f"  - {exp['name']:24s} | R@5={s['recall_at_5']:.3f} | MRR={s['mrr']:.3f} | "
            f"Faith={s['faithfulness']:.3f} | Abst={s['abstention_accuracy']:.3f} | "
            f"p95={s['p95_latency_ms']:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
