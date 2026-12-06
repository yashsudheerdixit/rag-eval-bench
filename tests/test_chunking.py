"""Unit tests for deterministic fixed and section-aware Markdown chunking."""

from __future__ import annotations

from src.config import PROJECT_ROOT
from src.ingestion import Document, chunk_corpus, chunk_document, load_corpus


def _sample_doc() -> Document:
    content = (
        "# Main Document Title\n\n"
        "## Section Alpha\n"
        + " ".join(f"alpha{i}" for i in range(120))
        + "\n\n## Section Beta\n"
        + " ".join(f"beta{i}" for i in range(160))
    )
    return Document(
        doc_id="sample_doc",
        source_file="sample_doc.md",
        title="Main Document Title",
        content=content,
    )


def test_fixed_chunking_is_deterministic_and_tracks_char_spans() -> None:
    doc = _sample_doc()
    first = chunk_document(doc, strategy="fixed", chunk_size=80, chunk_overlap=16)
    second = chunk_document(doc, strategy="fixed", chunk_size=80, chunk_overlap=16)

    assert len(first) == len(second) > 1
    assert [c.model_dump() for c in first] == [c.model_dump() for c in second]

    for idx, chunk in enumerate(first):
        assert chunk.chunk_id == f"sample_doc#{idx}"
        assert chunk.metadata.doc_id == "sample_doc"
        assert chunk.metadata.source_file == "sample_doc.md"
        assert chunk.metadata.chunk_index == idx
        start, end = chunk.metadata.char_span
        assert 0 <= start < end <= len(doc.content)
        assert chunk.text == doc.content[start:end].strip()


def test_markdown_section_chunking_preserves_section_titles() -> None:
    doc = _sample_doc()
    chunks = chunk_document(doc, strategy="markdown", chunk_size=200, chunk_overlap=32)

    assert len(chunks) == 2
    assert "Section Alpha" in chunks[0].metadata.section_title
    assert "Section Beta" in chunks[1].metadata.section_title
    assert "alpha0" in chunks[0].text
    assert "beta0" in chunks[1].text


def test_corpus_loader_and_chunking_across_curated_docs() -> None:
    docs = load_corpus(PROJECT_ROOT / "data" / "corpus")
    assert 15 <= len(docs) <= 25
    chunks_256 = chunk_corpus(docs, strategy="fixed", chunk_size=256, chunk_overlap=32)
    chunks_512 = chunk_corpus(docs, strategy="markdown", chunk_size=512, chunk_overlap=64)

    assert len(chunks_256) > len(docs)
    assert len(chunks_512) >= len(docs)
    assert all(c.metadata.section_title for c in chunks_512)
