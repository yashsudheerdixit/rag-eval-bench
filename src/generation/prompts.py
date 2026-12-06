"""Strict grounding prompt templates for citation-backed RAG generation."""

from __future__ import annotations

from src.retrieval.bm25_index import RetrievedChunk

SYSTEM_PROMPT = """You are a precise technical assistant for an engineering knowledge base.
Rules you MUST follow without exception:
1. Answer ONLY using facts explicitly stated in the provided Context Excerpts.
2. Every factual statement MUST include an inline citation in the exact format [doc_id#chunk_index], matching the chunk header (e.g., [sql_postgres_mvcc_vacuum#1]).
3. Do NOT extrapolate, guess, or bring in external knowledge—even if the topic sounds familiar.
4. If the Context Excerpts do not contain sufficient evidence to answer the specific question (for example, the question asks about a technology, policy ID, or threshold not documented in the excerpts), reply EXACTLY with:
Insufficient context: the retrieved knowledge base excerpts do not contain enough evidence to answer this question.
"""


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit citation IDs and section titles."""
    sections: list[str] = []
    for item in chunks:
        meta = item.chunk.metadata
        sections.append(
            f"### Source [{item.chunk.chunk_id}] (Section: {meta.section_title}, Score: {item.score:.4f})\n"
            f"{item.chunk.text}"
        )
    return "\n\n".join(sections)


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Construct the user prompt with question and retrieved context blocks."""
    context_block = format_context_block(chunks)
    return (
        f"Question: {question}\n\n"
        f"Context Excerpts:\n{context_block}\n\n"
        "Instructions: Provide a concise, grounded answer with inline [doc_id#chunk_index] citations, "
        "or respond with 'Insufficient context: ...' if the excerpts do not directly answer the question."
    )
