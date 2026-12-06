"""Markdown corpus loader with deterministic ordering."""

from __future__ import annotations

import re
from pathlib import Path

from src.ingestion.schemas import Document

HEADING_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def extract_document_title(content: str, fallback: str) -> str:
    """Extract the top-level Markdown H1 title, or fall back to filename stem."""
    match = HEADING_H1_RE.search(content)
    if match:
        return match.group(1).strip()
    return fallback.replace("_", " ").title()


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load all Markdown files from corpus_dir sorted deterministically by filename."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    documents: list[Document] = []
    for md_path in sorted(corpus_dir.glob("*.md"), key=lambda p: p.name):
        raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        doc_id = md_path.stem
        title = extract_document_title(raw, doc_id)
        documents.append(
            Document(
                doc_id=doc_id,
                source_file=md_path.name,
                title=title,
                content=raw,
            )
        )
    return documents
