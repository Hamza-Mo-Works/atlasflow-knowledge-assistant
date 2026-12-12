"""Offline ingestion pipeline: manifest + markdown -> chunks.jsonl + report.

Reads the knowledge base (read-only), validates the manifest against it,
chunks every document, and writes generated artifacts under ``ARTIFACTS_DIR``.
No network calls are made. Output is deterministic, so re-running on the
same inputs rewrites byte-identical files (idempotent).

Run: ``python -m atlasflow.ingestion.pipeline``
"""

import argparse
import hashlib
import json
import logging
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

from atlasflow.config import Settings, get_settings
from atlasflow.ingestion.chunking import ChunkingError, chunk_document
from atlasflow.ingestion.manifest import ManifestError, load_validated_manifest
from atlasflow.ingestion.tokens import Tokenizer, TokenizerUnavailableError, get_tokenizer
from atlasflow.logging_setup import configure_logging
from atlasflow.schemas import Chunk

logger = logging.getLogger(__name__)

CHUNKS_FILENAME = "chunks.jsonl"
REPORT_FILENAME = "ingestion_report.json"


@dataclass(frozen=True)
class IngestionResult:
    chunks: list[Chunk]
    report: dict


def _build_report(
    chunks: list[Chunk],
    doc_hashes: dict[str, str],
    tokenizer: Tokenizer,
    settings: Settings,
) -> dict:
    counts: dict[str, int] = {doc_id: 0 for doc_id in doc_hashes}
    for chunk in chunks:
        counts[chunk.doc_id] += 1
    tokens = [c.token_count for c in chunks]
    corpus_hash = hashlib.sha256(
        "".join(f"{d}:{h}\n" for d, h in sorted(doc_hashes.items())).encode()
    ).hexdigest()
    return {
        "tokenizer": tokenizer.name,
        "tokenizer_exact": tokenizer.exact,
        "chunk_max_tokens": settings.chunk_max_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "document_count": len(doc_hashes),
        "chunk_count": len(chunks),
        "split_section_count": len({(c.doc_id, c.line_start) for c in chunks if c.part_count > 1}),
        "chunks_over_limit": sum(t > settings.chunk_max_tokens for t in tokens),
        "tokens": {
            "min": min(tokens),
            "max": max(tokens),
            "mean": round(statistics.fmean(tokens), 1),
            "median": statistics.median(tokens),
            "total": sum(tokens),
        },
        "corpus_sha256": corpus_hash,
        "documents": {
            doc_id: {"chunks": counts[doc_id], "source_sha256": doc_hashes[doc_id]}
            for doc_id in doc_hashes
        },
    }


def run_ingestion(settings: Settings, tokenizer: Tokenizer | None = None) -> IngestionResult:
    """Validate the manifest, chunk all documents and return chunks + report."""
    tokenizer = tokenizer or get_tokenizer(settings.tokenizer, settings.tokenizer_encoding)
    manifest = load_validated_manifest(settings.manifest_path, settings.kb_dir)
    logger.info("Manifest valid: %d documents. Tokenizer: %s", len(manifest.documents), tokenizer.name)

    chunks: list[Chunk] = []
    doc_hashes: dict[str, str] = {}
    for meta in sorted(manifest.documents, key=lambda m: m.doc_id):
        raw = (settings.kb_dir / meta.filename).read_bytes()
        doc_hashes[meta.doc_id] = hashlib.sha256(raw).hexdigest()
        doc_chunks = chunk_document(
            raw.decode("utf-8"),
            meta,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            count=tokenizer.count,
        )
        if not doc_chunks:
            raise ValueError(f"{meta.doc_id}: produced no chunks")
        chunks.extend(doc_chunks)
    return IngestionResult(chunks, _build_report(chunks, doc_hashes, tokenizer, settings))


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    os.replace(tmp, path)


def write_artifacts(result: IngestionResult, artifacts_dir: Path) -> tuple[Path, Path]:
    """Write chunks.jsonl and ingestion_report.json (deterministic content)."""
    chunks_path = artifacts_dir / CHUNKS_FILENAME
    report_path = artifacts_dir / REPORT_FILENAME
    _write_text_atomic(chunks_path, "".join(c.model_dump_json() + "\n" for c in result.chunks))
    _write_text_atomic(
        report_path,
        json.dumps(result.report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    return chunks_path, report_path


def load_chunks(artifacts_dir: Path) -> list[Chunk]:
    """Read previously generated chunks (shared by Pinecone and BM25 later)."""
    path = artifacts_dir / CHUNKS_FILENAME
    with open(path, encoding="utf-8") as handle:
        return [Chunk.model_validate_json(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline document ingestion.")
    parser.add_argument(
        "--tokenizer",
        choices=["tiktoken", "approx"],
        help="Override TOKENIZER. 'approx' is an offline estimate for testing only.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    try:
        tokenizer = get_tokenizer(args.tokenizer or settings.tokenizer, settings.tokenizer_encoding)
        result = run_ingestion(settings, tokenizer)
    except (TokenizerUnavailableError, ManifestError, ChunkingError) as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1
    chunks_path, report_path = write_artifacts(result, settings.artifacts_dir)
    logger.info("Wrote %s and %s", chunks_path, report_path)
    print(json.dumps({k: v for k, v in result.report.items() if k != "documents"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
