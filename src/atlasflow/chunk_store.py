"""Canonical chunk records (``artifacts/chunks.jsonl``): loading and validation.

The local chunk file is the single source of truth for chunk text and source
metadata. Pinecone holds vectors plus a metadata copy for inspection, but
evidence shown to the model and to users is always hydrated from these records,
and a vector whose ``content_hash`` no longer matches is treated as stale.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from atlasflow.errors import KnowledgeBaseDataError
from atlasflow.ingestion.pipeline import CHUNKS_FILENAME, REPORT_FILENAME
from atlasflow.schemas import Chunk

logger = logging.getLogger(__name__)

# text-embedding-3-* and ada-002 accept at most 8191 input tokens.
EMBEDDING_INPUT_TOKEN_LIMIT = 8191


@dataclass(frozen=True)
class LoadedChunks:
    chunks: list[Chunk]
    file_sha256: str  # hash of chunks.jsonl bytes
    source_corpus_sha256: str | None  # from ingestion_report.json, when present
    by_id: dict[str, Chunk]


def _read_report(artifacts_dir: Path) -> dict | None:
    path = artifacts_dir / REPORT_FILENAME
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KnowledgeBaseDataError(f"{REPORT_FILENAME} is unreadable: {type(exc).__name__}") from exc
    return report if isinstance(report, dict) else None


def _validate_chunk(chunk: Chunk, line_no: int) -> None:
    where = f"{CHUNKS_FILENAME} line {line_no} ({chunk.chunk_id})"
    if not chunk.chunk_id.startswith(f"{chunk.doc_id}:c"):
        raise KnowledgeBaseDataError(f"{where}: chunk_id does not belong to doc_id {chunk.doc_id!r}")
    if not chunk.text.strip() or not chunk.embedding_text.strip():
        raise KnowledgeBaseDataError(f"{where}: empty text")
    expected = hashlib.sha256(chunk.embedding_text.encode("utf-8")).hexdigest()
    if chunk.content_hash != expected:
        raise KnowledgeBaseDataError(f"{where}: content_hash does not match embedding_text")
    if not 0 < chunk.token_count <= EMBEDDING_INPUT_TOKEN_LIMIT:
        raise KnowledgeBaseDataError(f"{where}: token_count {chunk.token_count} is out of range")
    if not 1 <= chunk.line_start <= chunk.line_end:
        raise KnowledgeBaseDataError(f"{where}: invalid line range")


def load_validated_chunks(artifacts_dir: Path) -> LoadedChunks:
    """Load ``chunks.jsonl`` and validate it; raise ``KnowledgeBaseDataError`` on any problem.

    Checks: parseable records, unique chunk IDs, ID/document consistency, non-empty
    text, ``content_hash`` integrity, and agreement with ``ingestion_report.json``
    (chunk count) when that report exists.
    """
    path = artifacts_dir / CHUNKS_FILENAME
    if not path.is_file():
        raise KnowledgeBaseDataError(
            f"{CHUNKS_FILENAME} not found in the artifacts directory; "
            "run `python -m atlasflow.ingestion.pipeline` first."
        )
    raw = path.read_bytes()
    chunks: list[Chunk] = []
    by_id: dict[str, Chunk] = {}
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            chunk = Chunk.model_validate_json(line)
        except ValidationError as exc:
            raise KnowledgeBaseDataError(
                f"{CHUNKS_FILENAME} line {line_no} is not a valid chunk record "
                f"({exc.error_count()} validation errors)"
            ) from exc
        _validate_chunk(chunk, line_no)
        if chunk.chunk_id in by_id:
            raise KnowledgeBaseDataError(f"Duplicate chunk_id in {CHUNKS_FILENAME}: {chunk.chunk_id}")
        by_id[chunk.chunk_id] = chunk
        chunks.append(chunk)
    if not chunks:
        raise KnowledgeBaseDataError(f"{CHUNKS_FILENAME} contains no chunks")

    report = _read_report(artifacts_dir)
    source_hash = None
    if report is None:
        logger.warning("%s not found; chunk count could not be cross-checked", REPORT_FILENAME)
    else:
        if report.get("chunk_count") != len(chunks):
            raise KnowledgeBaseDataError(
                f"{CHUNKS_FILENAME} has {len(chunks)} chunks but {REPORT_FILENAME} records "
                f"{report.get('chunk_count')}; re-run ingestion so the artifacts agree."
            )
        source_hash = report.get("corpus_sha256")
    return LoadedChunks(chunks, hashlib.sha256(raw).hexdigest(), source_hash, by_id)


_cache: dict[tuple[str, int, int], LoadedChunks] = {}


def get_canonical_chunks(artifacts_dir: Path) -> LoadedChunks:
    """Validated chunks, cached until ``chunks.jsonl`` changes (path, mtime, size)."""
    path = artifacts_dir / CHUNKS_FILENAME
    try:
        stat = path.stat()
    except OSError:
        return load_validated_chunks(artifacts_dir)  # raises a descriptive error
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if key not in _cache:
        _cache.clear()
        _cache[key] = load_validated_chunks(artifacts_dir)
    return _cache[key]
