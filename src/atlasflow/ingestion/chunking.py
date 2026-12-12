"""Markdown structure-aware chunking.

Strategy:
1. Parse the document into sections delimited by H1/H2/H3 headings
   (H4+ and everything inside fenced code blocks is ordinary body text).
2. Each section with body text becomes one chunk. A heading with no body of
   its own (e.g. a parent that only introduces sub-sections) produces no
   chunk, but remains in the ``section_path`` of its children.
3. Sections whose embedded text exceeds the token budget are split with a
   recursive splitter (paragraph -> line -> sentence -> word), using the
   configured overlap.
4. The heading breadcrumb (``H1 > H2 > H3``) is prepended to the text that
   is embedded and BM25-indexed, so every chunk carries its context.

Chunk IDs are ``<doc_id>:c<NNN>`` where NNN is the ordinal of the chunk in
the document: deterministic for identical input and chunking settings.

Known limitations:
- Parts of a recursively split section all inherit the parent section's
  ``line_start``/``line_end``; per-part line ranges are not computed. Each
  part's text is still a verbatim slice of that section.
- Ordinal IDs are not stable across edits: inserting or removing a section
  shifts the IDs of every later chunk in that document. ``content_hash``
  identifies changed content; stale vectors are handled by Phase 3 indexing.
"""

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from atlasflow.ingestion.tokens import TokenCounter
from atlasflow.schemas import Chunk, DocumentMeta

_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(\S.*?)[ \t]*$")
_FENCE_RE = re.compile(r"^\s{0,3}(```|~~~)")
_SPLIT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class ChunkingError(ValueError):
    """Raised when a document cannot be chunked within the configured limits."""


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]
    body: str
    line_start: int
    line_end: int


def _scan(markdown: str) -> Iterator[tuple[int, str, int | None]]:
    """Yield ``(line_no, text, heading_level)``; level is None for body lines."""
    in_fence = False
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            yield line_no, line, None
            continue
        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            yield line_no, match.group(2), len(match.group(1))
        else:
            yield line_no, line, None


def extract_title(markdown: str) -> str | None:
    """Return the text of the first H1 heading, or None."""
    for _, text, level in _scan(markdown):
        if level == 1:
            return text
    return None


def parse_sections(markdown: str, fallback_title: str) -> list[Section]:
    """Split markdown into sections that have body text."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    path: tuple[str, ...] = (fallback_title,)
    heading_line = 0
    body: list[tuple[int, str]] = []

    def flush() -> None:
        lines = [(n, t) for n, t in body if t.strip()]
        if not lines:
            return
        text = "\n".join(t for _, t in body).strip()
        sections.append(
            Section(
                path=path,
                body=text,
                line_start=heading_line or lines[0][0],
                line_end=lines[-1][0],
            )
        )

    for line_no, text, level in _scan(markdown):
        if level is None:
            body.append((line_no, text))
            continue
        flush()
        body = []
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        path = tuple(title for _, title in stack)
        heading_line = line_no
    flush()
    return sections


def _breadcrumb(path: tuple[str, ...]) -> str:
    return " > ".join(path)


def _split_oversized(body: str, budget: int, overlap: int, count: TokenCounter) -> list[str]:
    if budget <= overlap:
        raise ChunkingError(
            f"Heading context leaves a {budget}-token budget, which is not larger than "
            f"the {overlap}-token overlap; increase CHUNK_MAX_TOKENS."
        )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=overlap,
        length_function=count,
        separators=_SPLIT_SEPARATORS,
        keep_separator="end",
    )
    return [part for part in splitter.split_text(body) if part.strip()]


def chunk_document(
    markdown: str,
    meta: DocumentMeta,
    *,
    max_tokens: int,
    overlap_tokens: int,
    count: TokenCounter,
) -> list[Chunk]:
    """Chunk one document using the manifest metadata for ``meta``."""
    chunks: list[Chunk] = []
    related_ids = sorted({rel.doc_id for rel in meta.related_documents})

    for section in parse_sections(markdown, meta.title):
        prefix = f"{_breadcrumb(section.path)}\n\n"
        if count(prefix + section.body) <= max_tokens:
            parts = [section.body]
        else:
            parts = _split_oversized(
                section.body, max_tokens - count(prefix), overlap_tokens, count
            )

        for part_index, part in enumerate(parts):
            embedding_text = prefix + part
            token_count = count(embedding_text)
            if token_count > max_tokens:
                raise ChunkingError(
                    f"{meta.doc_id}: chunk under '{_breadcrumb(section.path)}' has "
                    f"{token_count} tokens, above the {max_tokens} limit."
                )
            chunk_index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}:c{chunk_index:03d}",
                    doc_id=meta.doc_id,
                    filename=meta.filename,
                    doc_title=meta.title,
                    section_path=list(section.path),
                    chunk_index=chunk_index,
                    part_index=part_index,
                    part_count=len(parts),
                    line_start=section.line_start,
                    line_end=section.line_end,
                    text=part,
                    embedding_text=embedding_text,
                    token_count=token_count,
                    content_hash=hashlib.sha256(embedding_text.encode("utf-8")).hexdigest(),
                    category=meta.category,
                    source_type=meta.source_type,
                    authority_level=meta.authority.level,
                    authoritative_for=list(meta.authority.authoritative_for),
                    status=meta.status.value,
                    doc_date=meta.date.value if meta.date else None,
                    doc_date_kind=meta.date.kind if meta.date else None,
                    topics=list(meta.topics),
                    related_doc_ids=related_ids,
                )
            )
    return chunks
