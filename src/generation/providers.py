"""LLM provider abstractions: Gemini, Groq, and deterministic grounded extractive fallback."""

from __future__ import annotations

import os
import re
from typing import Protocol

import httpx

from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.retrieval.bm25_index import RetrievedChunk
from src.retrieval.tokenizer import extract_identifiers, tokenize

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class LLMProvider(Protocol):
    """Protocol for generation backends."""

    name: str

    def generate(self, question: str, chunks: list[RetrievedChunk], temperature: float = 0.0) -> str: ...


class GeminiProvider:
    """Google Gemini REST API provider using GEMINI_API_KEY."""

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.timeout = timeout
        self.name = f"gemini:{self.model}"

    def generate(self, question: str, chunks: list[RetrievedChunk], temperature: float = 0.0) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": build_user_prompt(question, chunks)}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": 512},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates", [])
        if not candidates:
            return "Insufficient context: no generation candidates returned."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts).strip()


class GroqProvider:
    """Groq OpenAI-compatible REST API provider using GROQ_API_KEY."""

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self.timeout = timeout
        self.name = f"groq:{self.model}"

    def generate(self, question: str, chunks: list[RetrievedChunk], temperature: float = 0.0) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, chunks)},
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices", [])
        if not choices:
            return "Insufficient context: no generation choices returned."
        return str(choices[0].get("message", {}).get("content", "")).strip()


def _clean_sentence(raw: str) -> str:
    """Strip Markdown heading prefixes and list bullets for clean extractive synthesis."""
    line = raw.strip()
    line = re.sub(r"^#{1,6}\s+", "", line)
    line = re.sub(r"^[-*+]\s+", "", line)
    line = re.sub(r"^\d+\.\s+", "", line)
    return line.strip()


class ExtractiveFallbackProvider:
    """Deterministic, zero-API-key grounded extractive generator.

    Scores individual sentences across the top retrieved chunks against the question,
    selects high-overlap non-redundant sentences (promoting multi-doc coverage when
    relevant), and attaches exact `[doc_id#chunk_index]` inline citations.
    """

    name = "extractive_fallback"

    def generate(self, question: str, chunks: list[RetrievedChunk], temperature: float = 0.0) -> str:
        _ = temperature
        if not chunks:
            return (
                "Insufficient context: the retrieved knowledge base excerpts do not contain "
                "enough evidence to answer this question."
            )

        q_tokens = set(tokenize(question))
        q_ids = extract_identifiers(question)

        scored_sentences: list[tuple[float, float, str, str, str]] = []
        for rank_idx, item in enumerate(chunks[:5]):
            chunk = item.chunk
            raw_parts = SENTENCE_SPLIT_RE.split(chunk.text)
            for part in raw_parts:
                raw_stripped = part.strip()
                # Skip Markdown headings, tiny fragments, or code fences
                if raw_stripped.startswith("#"):
                    continue
                sent = _clean_sentence(raw_stripped)
                if len(sent) < 24 or sent.startswith("```") or sent.endswith(":"):
                    continue
                s_tokens = set(tokenize(sent))
                if not s_tokens:
                    continue
                s_ids = extract_identifiers(sent)
                token_overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                id_bonus = (len(q_ids & s_ids) / len(q_ids)) * 0.40 if q_ids else 0.0
                if token_overlap == 0.0 and id_bonus == 0.0:
                    continue
                rank_prior = 0.25 / (rank_idx + 1)
                concrete_bonus = 0.06 if s_ids else 0.0
                score = token_overlap + id_bonus + rank_prior + concrete_bonus
                scored_sentences.append(
                    (score, token_overlap, chunk.metadata.doc_id, chunk.chunk_id, sent)
                )

        if not scored_sentences:
            top = chunks[0].chunk
            snippet = _clean_sentence(top.text.splitlines()[0])[:240]
            return f"{snippet} [{top.chunk_id}]."

        scored_sentences.sort(key=lambda x: (-x[0], x[3], x[4]))

        selected: list[tuple[str, str]] = []
        seen_normalized: set[str] = set()
        covered_docs: set[str] = set()

        # First pass: take top distinct relevant documents that strongly overlap the query
        for _score, overlap, doc_id, chunk_id, sent in scored_sentences:
            norm = sent.lower()
            if norm in seen_normalized:
                continue
            if doc_id not in covered_docs and (not covered_docs or overlap >= 0.22):
                selected.append((chunk_id, sent))
                seen_normalized.add(norm)
                covered_docs.add(doc_id)
            if len(selected) >= 3:
                break

        # Second pass: fill up to 4 highest-scoring grounded sentences overall
        if len(selected) < 4:
            for _score, _overlap, _doc_id, chunk_id, sent in scored_sentences:
                norm = sent.lower()
                if norm in seen_normalized:
                    continue
                selected.append((chunk_id, sent))
                seen_normalized.add(norm)
                if len(selected) >= 4:
                    break

        formatted_parts: list[str] = []
        for chunk_id, sent in selected:
            trimmed = sent.rstrip(".")
            formatted_parts.append(f"{trimmed} [{chunk_id}].")
        return " ".join(formatted_parts)


def resolve_provider(preferred: str | None = None) -> LLMProvider:
    """Resolve active LLM provider from explicit choice or environment variables."""
    if preferred == "extractive":
        return ExtractiveFallbackProvider()

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if preferred == "gemini" and gemini_key:
        return GeminiProvider(api_key=gemini_key)
    if preferred == "groq" and groq_key:
        return GroqProvider(api_key=groq_key)

    if preferred is None:
        if gemini_key:
            return GeminiProvider(api_key=gemini_key)
        if groq_key:
            return GroqProvider(api_key=groq_key)

    return ExtractiveFallbackProvider()
