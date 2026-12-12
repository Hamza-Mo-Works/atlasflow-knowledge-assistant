"""Manual indexing pipeline: canonical chunks -> embeddings -> Pinecone namespace.

Run by the project owner (it makes paid OpenAI calls and writes to Pinecone)::

    python -m atlasflow.indexing.pipeline --dry-run        # plan only: no embedding, no writes
    python -m atlasflow.indexing.pipeline                  # embed + upsert new/changed chunks
    python -m atlasflow.indexing.pipeline --delete-stale   # also delete vectors no longer in the corpus

Safety and recovery model
-------------------------
1. ``chunks.jsonl`` is validated first (hashes, IDs, agreement with the ingestion report).
2. The index must be ready and match the configured dimensions, metric and dense type.
3. Only new or changed chunks are embedded and upserted; unchanged chunks are skipped, so
   re-running on an unchanged corpus makes no OpenAI call and writes nothing. Vector IDs
   are the deterministic chunk IDs, so upserts overwrite rather than duplicate.
4. All embeddings are generated and validated BEFORE the first write, and every upsert
   must succeed BEFORE anything is deleted.
5. Vectors that exist in the namespace but not in the corpus are "stale". They are only
   reported unless ``--delete-stale`` is given; then exactly those IDs are deleted from
   the configured namespace. Nothing else can be deleted (see ``vectorstore``).
6. Partial failure: the run stops at the first failed batch, records what succeeded and
   failed, and deletes nothing. Re-running is safe and resumes (unchanged vectors skip).
7. Pinecone counts are eventually consistent, so the final count check polls for a
   bounded time and reports ``count_verified`` honestly; re-run ``--dry-run`` later to confirm.
"""

import argparse
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from atlasflow.chunk_store import load_validated_chunks
from atlasflow.clients import get_embeddings, get_pinecone_client
from atlasflow.config import ConfigError, Settings, get_settings
from atlasflow.embedding import embed_documents
from atlasflow.errors import AtlasFlowError, ExternalServiceError
from atlasflow.indexing.records import IndexingPlan, build_vector, plan_indexing, vector_id
from atlasflow.logging_setup import configure_logging
from atlasflow.vectorstore import DELETE_BATCH_SIZE, NamespaceStore, batched, validate_index

logger = logging.getLogger(__name__)

INDEXING_REPORT_FILENAME = "indexing_report.json"
VERIFY_ATTEMPTS = 10
VERIFY_INTERVAL_S = 3.0
TOKEN_BASIS = (
    "sum of chunk token_count from ingestion (tokenizer recorded in ingestion_report.json); "
    "local count, not API-reported usage"
)

IndexingStatus = Literal["completed", "completed_with_stale_vectors", "dry_run", "failed"]


class IndexingReport(BaseModel):
    """Actual outcome of one indexing run (only measured values; unknowns stay null)."""

    model_config = ConfigDict(extra="forbid")

    status: IndexingStatus = "failed"
    dry_run: bool = False
    started_at: str
    finished_at: str | None = None
    index_name: str | None = None
    namespace: str | None = None
    embedding_model: str
    embedding_dimensions: int
    chunk_count: int = 0
    chunks_file_sha256: str | None = None
    source_corpus_sha256: str | None = None
    unchanged_chunks: int = 0
    planned_upserts: int = 0
    embedded_chunks: int = 0
    embedding_tokens_local_count: int = 0
    embedding_token_basis: str = TOKEN_BASIS
    upserted_ok: int = 0
    upsert_failed_ids: list[str] = Field(default_factory=list)
    upsert_not_attempted: int = 0
    stale_vector_ids: list[str] = Field(default_factory=list)
    stale_vectors_deleted: int = 0
    stale_vectors_remaining: int = 0
    expected_vector_count: int | None = None
    observed_vector_count: int | None = None
    count_verified: bool | None = None
    timings_s: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    notes: list[str] = Field(default_factory=list)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _await_vector_count(
    store: NamespaceStore, expected: int, attempts: int, interval_s: float, sleep: Callable[[float], None]
) -> tuple[int | None, bool]:
    """Poll the (eventually consistent) namespace count until it equals ``expected``."""
    observed: int | None = None
    for attempt in range(attempts):
        observed = store.vector_count()
        if observed == expected:
            return observed, True
        if attempt < attempts - 1:
            sleep(interval_s)
    return observed, False


def _upsert_all(
    store: NamespaceStore, vectors: list[dict[str, Any]], batch_size: int, report: IndexingReport
) -> bool:
    """Upsert in batches; stop at the first failure. Returns True when every batch succeeded."""
    for start in range(0, len(vectors), batch_size):
        batch = vectors[start : start + batch_size]
        ids = [v["id"] for v in batch]
        try:
            upserted = store.upsert(batch)
            if upserted != len(batch):
                raise ExternalServiceError(
                    "Pinecone", "upsert vectors", "service", f"upserted {upserted} of {len(batch)}"
                )
        except ExternalServiceError as exc:
            report.upsert_failed_ids = ids
            report.upsert_not_attempted = len(vectors) - start - len(batch)
            report.error = str(exc)
            report.notes.append(
                "Upsert stopped at the first failed batch; nothing was deleted. "
                "Re-running is safe: vectors already written are skipped as unchanged."
            )
            return False
        report.upserted_ok += len(batch)
        logger.info("Upserted %d/%d vectors", report.upserted_ok, len(vectors))
    return True


def _delete_stale(store: NamespaceStore, stale_ids: list[str], report: IndexingReport) -> bool:
    for batch in batched(stale_ids, DELETE_BATCH_SIZE):
        try:
            store.delete_ids(batch)
        except ExternalServiceError as exc:
            report.error = str(exc)
            report.notes.append(
                "New vectors were written, but deleting stale vectors failed part-way. "
                "Re-run with --delete-stale to finish."
            )
            return False
        report.stale_vectors_deleted += len(batch)
    return True


def _execute(
    settings: Settings,
    report: IndexingReport,
    *,
    pinecone_client: Any | None,
    index: Any | None,
    embeddings: Any | None,
    delete_stale: bool,
    dry_run: bool,
    sleep: Callable[[float], None],
    verify_attempts: int,
    verify_interval_s: float,
) -> None:
    timings = report.timings_s

    def stage_done(name: str, started: float) -> None:
        timings[name] = round(time.perf_counter() - started, 3)

    started = time.perf_counter()
    namespace = settings.require_pinecone_namespace()
    report.namespace = namespace
    loaded = load_validated_chunks(settings.artifacts_dir)
    chunks = loaded.chunks
    report.chunk_count = len(chunks)
    report.chunks_file_sha256 = loaded.file_sha256
    report.source_corpus_sha256 = loaded.source_corpus_sha256
    stage_done("load_chunks", started)

    started = time.perf_counter()
    client = pinecone_client if pinecone_client is not None else get_pinecone_client(settings)
    info = validate_index(client, settings)
    report.index_name = info.name
    if index is None:
        index = client.Index(host=info.host)
    store = NamespaceStore.from_settings(settings, index)
    stage_done("validate_index", started)

    started = time.perf_counter()
    corpus_ids = {vector_id(c) for c in chunks}
    existing_ids = store.list_ids()
    existing_metadata = store.fetch_metadata([i for i in existing_ids if i in corpus_ids])
    plan: IndexingPlan = plan_indexing(chunks, settings, existing_ids, existing_metadata)
    report.unchanged_chunks = len(plan.unchanged_ids)
    report.planned_upserts = len(plan.to_upsert)
    report.stale_vector_ids = plan.stale_ids
    stage_done("plan", started)
    logger.info(
        "Plan: %d chunks, %d unchanged, %d to upsert, %d stale in namespace",
        len(chunks),
        len(plan.unchanged_ids),
        len(plan.to_upsert),
        len(plan.stale_ids),
    )

    if dry_run:
        report.status = "dry_run"
        report.expected_vector_count = len(chunks)
        report.observed_vector_count = len(existing_ids)
        return

    if plan.to_upsert:
        started = time.perf_counter()
        embedder = embeddings if embeddings is not None else get_embeddings(settings)
        values = embed_documents(
            embedder,
            [c.embedding_text for c in plan.to_upsert],
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
        )
        report.embedded_chunks = len(values)
        report.embedding_tokens_local_count = sum(c.token_count for c in plan.to_upsert)
        stage_done("embed", started)

        started = time.perf_counter()
        vectors = [build_vector(c, v, settings) for c, v in zip(plan.to_upsert, values, strict=True)]
        ok = _upsert_all(store, vectors, settings.upsert_batch_size, report)
        stage_done("upsert", started)
        if not ok:
            report.status = "failed"
            return

    # Every embedding was validated and every upsert acknowledged: deleting is now safe.
    if plan.stale_ids and delete_stale:
        started = time.perf_counter()
        logger.warning(
            "Deleting %d stale vectors from namespace %r (explicitly authorized)",
            len(plan.stale_ids),
            namespace,
        )
        if not _delete_stale(store, plan.stale_ids, report):
            report.status = "failed"
            return
        stage_done("delete_stale", started)
    elif plan.stale_ids:
        report.stale_vectors_remaining = len(plan.stale_ids)
        report.notes.append(
            f"{len(plan.stale_ids)} stale vector(s) remain in the namespace and are NOT deleted. "
            "Review stale_vector_ids, then re-run with --delete-stale to remove exactly those IDs."
        )

    report.expected_vector_count = len(chunks) + report.stale_vectors_remaining
    started = time.perf_counter()
    try:
        report.observed_vector_count, report.count_verified = _await_vector_count(
            store, report.expected_vector_count, verify_attempts, verify_interval_s, sleep
        )
    except ExternalServiceError as exc:
        report.count_verified = None
        report.notes.append(f"Vector count could not be checked ({exc.kind}).")
    stage_done("verify_count", started)
    if report.count_verified is False:
        report.notes.append(
            f"Namespace count was {report.observed_vector_count}, expected "
            f"{report.expected_vector_count}, after bounded polling. Pinecone stats are eventually "
            "consistent; re-run with --dry-run later to confirm."
        )
    report.status = "completed_with_stale_vectors" if report.stale_vectors_remaining else "completed"


def run_indexing(
    settings: Settings,
    *,
    pinecone_client: Any | None = None,
    index: Any | None = None,
    embeddings: Any | None = None,
    delete_stale: bool = False,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    verify_attempts: int = VERIFY_ATTEMPTS,
    verify_interval_s: float = VERIFY_INTERVAL_S,
) -> IndexingReport:
    """Index the canonical chunks; always returns a report (and writes it unless dry-run)."""
    report = IndexingReport(
        started_at=_now(),
        dry_run=dry_run,
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
    )
    started = time.perf_counter()
    unexpected: Exception | None = None
    try:
        _execute(
            settings,
            report,
            pinecone_client=pinecone_client,
            index=index,
            embeddings=embeddings,
            delete_stale=delete_stale,
            dry_run=dry_run,
            sleep=sleep,
            verify_attempts=verify_attempts,
            verify_interval_s=verify_interval_s,
        )
    except (ConfigError, AtlasFlowError) as exc:
        report.status = "failed"
        report.error = str(exc)
        logger.error("Indexing failed: %s", exc)
    except Exception as exc:  # noqa: BLE001 - report first, then re-raise the bug
        report.status = "failed"
        report.error = f"Unexpected error: {type(exc).__name__}"
        unexpected = exc
    report.timings_s["total"] = round(time.perf_counter() - started, 3)
    report.finished_at = _now()
    if not dry_run:
        _write_json_atomic(settings.artifacts_dir / INDEXING_REPORT_FILENAME, report.model_dump())
    if unexpected is not None:
        raise unexpected
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embed the canonical chunks and index them into the configured Pinecone namespace."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and plan only: reads Pinecone, but no embedding calls and no writes.",
    )
    parser.add_argument(
        "--delete-stale",
        action="store_true",
        help="Authorize deleting vectors (by exact ID) that are in the namespace but not in the "
        "current corpus. Without this flag stale vectors are only reported.",
    )
    args = parser.parse_args(argv)
    if args.dry_run and args.delete_stale:
        parser.error("--dry-run and --delete-stale cannot be combined")

    settings = get_settings()
    configure_logging(settings.log_level)
    report = run_indexing(settings, delete_stale=args.delete_stale, dry_run=args.dry_run)

    summary = report.model_dump(exclude={"upsert_failed_ids", "stale_vector_ids"})
    summary["upsert_failed_count"] = len(report.upsert_failed_ids)
    summary["stale_vector_count"] = len(report.stale_vector_ids)
    print(json.dumps(summary, indent=2))
    if report.status == "failed":
        return 1
    if report.status == "completed_with_stale_vectors":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
