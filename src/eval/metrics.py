"""Quantitative retrieval and generation evaluation metrics."""

from __future__ import annotations

import math
import re

import numpy as np

from src.generation.engine import CITATION_RE, extract_citations
from src.retrieval.bm25_index import RetrievedChunk
from src.retrieval.tokenizer import extract_identifiers, tokenize

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Fraction of unique expected doc IDs present in top-k retrieved doc IDs."""
    if k <= 0 or not expected_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    top_k_docs = set(retrieved_doc_ids[:k])
    return len(expected & top_k_docs) / len(expected)


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """Reciprocal rank (1 / rank) of the first relevant document, or 0.0 if none."""
    if not expected_doc_ids or not retrieved_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ k with per-document deduplication.

    Only the first occurrence of each doc_id in retrieved_doc_ids[:k] receives relevance
    gain so multiple chunks from the same document cannot inflate DCG above IDCG.
    """
    if k <= 0 or not expected_doc_ids or not retrieved_doc_ids:
        return 0.0

    expected = set(expected_doc_ids)
    seen_docs: set[str] = set()
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected and doc_id not in seen_docs:
            dcg += 1.0 / math.log2(idx + 1)
            seen_docs.add(doc_id)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def context_precision_at_k(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    k: int,
) -> float:
    """Rank-aware Context Precision@k (MAP@k over top-k retrieved chunks)."""
    if k <= 0 or not expected_doc_ids or not retrieved_doc_ids:
        return 0.0

    expected = set(expected_doc_ids)
    relevant_seen = 0
    precision_sum = 0.0
    window = retrieved_doc_ids[:k]

    for idx, doc_id in enumerate(window, start=1):
        if doc_id in expected:
            relevant_seen += 1
            precision_sum += relevant_seen / idx

    denom = min(len(expected), k)
    # Also reward multi-chunk precision gracefully without exceeding 1.0
    return min(1.0, precision_sum / max(1, max(denom, relevant_seen)))


def p95_latency_ms(latencies: list[float]) -> float:
    """Compute 95th percentile latency in milliseconds."""
    if not latencies:
        return 0.0
    return float(np.percentile(latencies, 95))


def _split_claim_sentences(answer: str) -> list[str]:
    cleaned = CITATION_RE.sub("", answer).strip()
    parts = [p.strip(" .;\n\t") for p in SENTENCE_BOUNDARY_RE.split(cleaned)]
    return [p for p in parts if len(p) >= 8]


def faithfulness_score(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    abstained: bool = False,
) -> float:
    """Measure claim-to-context support ratio for an answer against retrieved chunks."""
    if abstained:
        return 1.0 if answer.lower().strip().startswith("insufficient context") else 0.0

    claims = _split_claim_sentences(answer)
    if not claims or not retrieved_chunks:
        return 0.0

    context_text = " ".join(
        f"{item.chunk.metadata.section_title} {item.chunk.text}" for item in retrieved_chunks
    )
    context_tokens = set(tokenize(context_text))
    context_ids = extract_identifiers(context_text)

    supported = 0
    for claim in claims:
        claim_tokens = set(tokenize(claim))
        if not claim_tokens:
            continue
        overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
        claim_ids = extract_identifiers(claim)
        ids_supported = (
            len(claim_ids & context_ids) / len(claim_ids) if claim_ids else 1.0
        )
        if overlap >= 0.45 or (overlap >= 0.30 and ids_supported >= 0.5):
            supported += 1

    return supported / len(claims)


def answer_relevancy_score(
    question: str,
    answer: str,
    expected_answer_points: list[str],
    is_unanswerable: bool,
    abstained: bool,
) -> float:
    """Evaluate answer relevancy and factual point coverage."""
    if is_unanswerable:
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0

    clean_answer = CITATION_RE.sub("", answer).lower()
    answer_tokens = set(tokenize(clean_answer))
    q_tokens = set(tokenize(question))

    if expected_answer_points:
        matched_points = 0.0
        for point in expected_answer_points:
            p_lower = point.lower()
            if p_lower in clean_answer:
                matched_points += 1.0
            else:
                p_tokens = set(tokenize(point))
                if p_tokens and (len(p_tokens & answer_tokens) / len(p_tokens)) >= 0.6:
                    matched_points += 0.8
        point_cov = matched_points / len(expected_answer_points)
    else:
        point_cov = 1.0 if clean_answer.strip() else 0.0

    q_align = (
        min(1.0, len(q_tokens & answer_tokens) / max(1, min(len(q_tokens), 4)))
        if q_tokens
        else 0.0
    )
    return min(1.0, 0.70 * point_cov + 0.30 * q_align)


def citation_accuracy_score(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    abstained: bool = False,
) -> float:
    """Verify inline [doc_id#chunk] citations exist in retrieved chunks and support the claim."""
    citations = extract_citations(answer)
    if abstained:
        return 1.0 if not citations else 0.0
    if not citations:
        return 0.0

    chunks_by_id = {item.chunk.chunk_id: item.chunk for item in retrieved_chunks}
    raw_sentences = [s.strip() for s in SENTENCE_BOUNDARY_RE.split(answer) if s.strip()]

    valid_hits = 0
    total_mentions = 0

    for sent in raw_sentences:
        sent_cites = CITATION_RE.findall(sent)
        if not sent_cites:
            continue
        sent_clean = CITATION_RE.sub("", sent)
        sent_tokens = set(tokenize(sent_clean))
        for cid in sent_cites:
            total_mentions += 1
            chunk = chunks_by_id.get(cid)
            if chunk is None:
                continue
            chunk_tokens = set(tokenize(f"{chunk.metadata.section_title} {chunk.text}"))
            if not sent_tokens:
                valid_hits += 1
                continue
            overlap = len(sent_tokens & chunk_tokens) / len(sent_tokens)
            if overlap >= 0.25:
                valid_hits += 1

    if total_mentions == 0:
        return 0.0
    return valid_hits / total_mentions


def abstention_summary(outcomes: list[tuple[bool, bool]]) -> dict[str, float]:
    """Compute abstention accuracy, unanswerable recall, and false-abstention rate.

    Each tuple in outcomes is (predicted_abstained, is_unanswerable).
    """
    if not outcomes:
        return {
            "abstention_accuracy": 0.0,
            "unanswerable_recall": 0.0,
            "false_abstention_rate": 0.0,
            "hallucination_rate": 0.0,
        }

    correct = sum(1 for pred, gold in outcomes if pred == gold)
    unans = [pred for pred, gold in outcomes if gold]
    ans = [pred for pred, gold in outcomes if not gold]

    unans_recall = (sum(1 for p in unans if p) / len(unans)) if unans else 1.0
    false_abst = (sum(1 for p in ans if p) / len(ans)) if ans else 0.0

    return {
        "abstention_accuracy": round(correct / len(outcomes), 4),
        "unanswerable_recall": round(unans_recall, 4),
        "false_abstention_rate": round(false_abst, 4),
        "hallucination_rate": round(1.0 - unans_recall, 4),
    }
