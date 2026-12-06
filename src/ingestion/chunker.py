"""Deterministic fixed-size and section-aware Markdown chunking strategies."""

from __future__ import annotations

import re
from typing import Literal

from src.ingestion.schemas import Chunk, ChunkMetadata, Document

WORD_SPAN_RE = re.compile(r"[A-Za-z0-9_.-]+|[^\w\s]")
HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _extract_heading_positions(text: str) -> list[tuple[int, int, str]]:
    """Return sorted list of (char_offset, heading_level, heading_title)."""
    headings: list[tuple[int, int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        match = HEADING_LINE_RE.match(stripped)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            headings.append((offset, level, title))
        offset += len(line)
    return headings


def _nearest_section_title(
    char_offset: int,
    headings: list[tuple[int, int, str]],
    default_title: str,
) -> str:
    """Resolve the active section breadcrumb at a character offset."""
    stack: list[tuple[int, str]] = []
    for h_offset, level, title in headings:
        if h_offset > char_offset:
            break
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    if not stack:
        return default_title
    if len(stack) == 1:
        return stack[0][1]
    return " > ".join(item[1] for item in stack[-2:])


def _slice_by_word_spans(
    text: str,
    base_offset: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int, int, int]]:
    """Split text into deterministic word windows preserving exact char spans.

    Returns tuples of (chunk_text, global_start, global_end, word_count).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
        )

    spans = [(m.start(), m.end()) for m in WORD_SPAN_RE.finditer(text)]
    if not spans:
        return []

    step = chunk_size - chunk_overlap
    windows: list[tuple[str, int, int, int]] = []
    idx = 0
    total_words = len(spans)

    while idx < total_words:
        end_idx = min(idx + chunk_size, total_words)
        char_start = spans[idx][0]
        char_end = spans[end_idx - 1][1]
        snippet = text[char_start:char_end].strip()
        if snippet:
            windows.append(
                (snippet, base_offset + char_start, base_offset + char_end, end_idx - idx)
            )
        if end_idx >= total_words:
            break
        idx += step

    return windows


def fixed_chunk_document(
    document: Document,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> list[Chunk]:
    """Chunk a document using fixed word-count sliding windows with overlap."""
    headings = _extract_heading_positions(document.content)
    windows = _slice_by_word_spans(
        document.content,
        base_offset=0,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[Chunk] = []
    for chunk_index, (text, start_char, end_char, word_count) in enumerate(windows):
        section_title = _nearest_section_title(start_char, headings, document.title)
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}#{chunk_index}",
                text=text,
                metadata=ChunkMetadata(
                    doc_id=document.doc_id,
                    source_file=document.source_file,
                    section_title=section_title,
                    chunk_index=chunk_index,
                    char_span=(start_char, end_char),
                    word_count=word_count,
                    strategy=f"fixed_{chunk_size}",
                ),
            )
        )
    return chunks


def _split_markdown_sections(document: Document) -> list[tuple[str, str, int]]:
    """Split a Markdown document into (section_title, section_text, start_offset) blocks.

    Splits on H2/H3 boundaries (keeping H1 doc title as breadcrumb context) and merges
    a standalone H1 preamble into the first H2 section when it contains no body text.
    """
    content = document.content
    lines = content.splitlines(keepends=True)
    raw_sections: list[tuple[str, int, int]] = []

    headings = _extract_heading_positions(content)
    split_points = [h for h in headings if h[1] >= 2]

    if not split_points:
        return [(document.title, content, 0)]

    # Check if text before first H2 has meaningful body beyond the H1 title
    first_h2_offset = split_points[0][0]
    preamble = content[:first_h2_offset].strip()
    preamble_lines = [
        ln.strip() for ln in preamble.splitlines() if ln.strip() and not ln.strip().startswith("# ")
    ]

    if preamble_lines:
        raw_sections.append((document.title, 0, first_h2_offset))

    for i, (offset, _level, _title) in enumerate(split_points):
        next_offset = split_points[i + 1][0] if i + 1 < len(split_points) else len(content)
        sec_start = 0 if (i == 0 and not preamble_lines) else offset
        sec_title = _nearest_section_title(offset, headings, document.title)
        raw_sections.append((sec_title, sec_start, next_offset))

    # Unused local `lines` kept clean
    _ = lines
    result: list[tuple[str, str, int]] = []
    for sec_title, start_off, end_off in raw_sections:
        sec_text = content[start_off:end_off]
        trimmed = sec_text.strip()
        if not trimmed:
            continue
        leading_ws = len(sec_text) - len(sec_text.lstrip())
        result.append((sec_title, trimmed, start_off + leading_ws))
    return result


def markdown_section_chunk_document(
    document: Document,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Chunk a Markdown document respecting section headings while enforcing max chunk_size.

    Adjacent small sections under the same document are packed greedily up to `chunk_size`
    only when a section is tiny (< 40 words) so section coherence stays high without creating
    micro-fragments. Oversized sections are split with sliding word overlap.
    """
    sections = _split_markdown_sections(document)
    if not sections:
        return []

    packed_blocks: list[tuple[str, str, int, int]] = []
    for sec_title, sec_text, sec_offset in sections:
        word_count = len(WORD_SPAN_RE.findall(sec_text))
        if word_count <= chunk_size:
            # Merge small sections (< 110 tokens) into the prior block when combined fits
            # within chunk_size, preserving meaningful section boundaries for larger sections.
            if packed_blocks and word_count < 110:
                prev_title, _prev_text, prev_offset, prev_words = packed_blocks[-1]
                if prev_words + word_count <= chunk_size:
                    merged_text = document.content[prev_offset : sec_offset + len(sec_text)].strip()
                    merged_words = len(WORD_SPAN_RE.findall(merged_text))
                    if merged_words <= chunk_size:
                        packed_blocks[-1] = (
                            f"{prev_title} / {sec_title}" if sec_title != prev_title else prev_title,
                            merged_text,
                            prev_offset,
                            merged_words,
                        )
                        continue
            packed_blocks.append((sec_title, sec_text, sec_offset, word_count))
        else:
            sub_windows = _slice_by_word_spans(
                sec_text,
                base_offset=sec_offset,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for sub_text, sub_start, _sub_end, sub_words in sub_windows:
                packed_blocks.append((sec_title, sub_text, sub_start, sub_words))

    chunks: list[Chunk] = []
    for chunk_index, (sec_title, block_text, start_char, word_count) in enumerate(packed_blocks):
        end_char = start_char + len(block_text)
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}#{chunk_index}",
                text=block_text,
                metadata=ChunkMetadata(
                    doc_id=document.doc_id,
                    source_file=document.source_file,
                    section_title=sec_title,
                    chunk_index=chunk_index,
                    char_span=(start_char, end_char),
                    word_count=word_count,
                    strategy=f"markdown_{chunk_size}",
                ),
            )
        )
    return chunks


def chunk_document(
    document: Document,
    strategy: Literal["fixed", "markdown"] = "fixed",
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> list[Chunk]:
    """Dispatch document chunking by configured strategy."""
    if strategy == "fixed":
        return fixed_chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if strategy == "markdown":
        return markdown_section_chunk_document(
            document, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    raise ValueError(f"Unsupported chunking strategy: {strategy}")


def chunk_corpus(
    documents: list[Document],
    strategy: Literal["fixed", "markdown"] = "fixed",
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> list[Chunk]:
    """Chunk an entire corpus deterministically preserving document order."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(
                doc,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
