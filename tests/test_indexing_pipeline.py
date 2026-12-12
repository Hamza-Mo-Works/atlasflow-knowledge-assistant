"""Offline tests for the manual indexing pipeline, using in-memory fakes only."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeEmbeddings, FakeIndex, FakePinecone
from helpers import FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, RAG_SETTINGS, make_chunk, make_chunks, write_artifacts
from pinecone.exceptions import ServiceException, UnauthorizedException

from atlasflow.config import Settings
from atlasflow.indexing import pipeline
from atlasflow.indexing.pipeline import INDEXING_REPORT_FILENAME, IndexingReport, run_indexing
from atlasflow.schemas import Chunk
from atlasflow.vectorstore import NamespaceStore

SettingsFactory = Callable[..., Settings]
NAMESPACE = "test-ns"


@dataclass
class Env:
    settings: Settings
    index: FakeIndex = field(default_factory=FakeIndex)
    embeddings: FakeEmbeddings = field(default_factory=lambda: FakeEmbeddings(64))
    pinecone: FakePinecone | None = None

    def __post_init__(self) -> None:
        if self.pinecone is None:
            self.pinecone = FakePinecone(self.index)

    def write(self, chunks: list[Chunk], **kwargs: Any) -> None:
        write_artifacts(self.settings.artifacts_dir, chunks, **kwargs)

    def run(self, **kwargs: Any) -> IndexingReport:
        kwargs.setdefault("sleep", lambda seconds: None)
        return run_indexing(
            self.settings,
            pinecone_client=self.pinecone,
            index=self.index,
            embeddings=self.embeddings,
            **kwargs,
        )

    def reset_calls(self) -> None:
        self.index.calls.clear()
        self.embeddings.document_batches.clear()

    @property
    def report_path(self) -> Path:
        return self.settings.artifacts_dir / INDEXING_REPORT_FILENAME

    def methods(self) -> list[str]:
        return [name for name, _ in self.index.calls]


@pytest.fixture
def env(settings_factory: SettingsFactory) -> Env:
    return Env(settings_factory(**RAG_SETTINGS))


def test_first_run_indexes_everything_in_configured_batches(env: Env) -> None:
    chunks = make_chunks(233, per_doc=25)
    env.write(chunks)
    report = env.run()

    assert report.status == "completed" and report.error is None
    assert report.chunk_count == report.embedded_chunks == report.upserted_ok == 233
    assert [len(b) for b in env.embeddings.document_batches] == [64, 64, 64, 41]
    upsert_sizes = [len(kw["ids"]) for name, kw in env.index.calls if name == "upsert"]
    assert upsert_sizes == [100, 100, 33]
    assert env.index.namespace_ids(NAMESPACE) == {c.chunk_id for c in chunks}
    assert report.expected_vector_count == report.observed_vector_count == 233
    assert report.count_verified is True


def test_vectors_use_chunk_ids_embedding_text_and_flat_metadata(env: Env) -> None:
    chunks = make_chunks(3)
    env.write(chunks)
    env.run()
    assert env.embeddings.document_batches == [[c.embedding_text for c in chunks]]
    for chunk in chunks:
        record = env.index.data[NAMESPACE][chunk.chunk_id]
        assert len(record["values"]) == 64
        md = record["metadata"]
        assert md["text"] == chunk.text and md["content_hash"] == chunk.content_hash
        assert all(v is not None and not isinstance(v, dict) for v in md.values())


def test_rerunning_an_unchanged_corpus_is_a_noop(env: Env) -> None:
    chunks = make_chunks(30)
    env.write(chunks)
    env.run()
    env.reset_calls()
    report = env.run()

    assert report.status == "completed"
    assert report.unchanged_chunks == 30 and report.planned_upserts == 0
    assert report.embedded_chunks == report.upserted_ok == 0
    assert env.embeddings.documents_embedded == 0  # no paid embedding calls
    assert "upsert" not in env.methods() and "delete" not in env.methods()
    assert len(env.index.data[NAMESPACE]) == 30  # no duplicates


def test_only_changed_chunks_are_reembedded(env: Env) -> None:
    chunks = make_chunks(20)
    env.write(chunks)
    env.run()
    env.reset_calls()
    chunks[4] = make_chunk(1, 4, text="Rewritten policy text about retention windows.")
    env.write(chunks)
    report = env.run()

    assert report.planned_upserts == report.upserted_ok == 1 and report.unchanged_chunks == 19
    assert env.embeddings.document_batches == [[chunks[4].embedding_text]]
    assert env.index.data[NAMESPACE][chunks[4].chunk_id]["metadata"]["text"] == chunks[4].text
    assert len(env.index.data[NAMESPACE]) == 20


def test_stale_vectors_are_reported_but_not_deleted_without_authorization(env: Env) -> None:
    chunks = make_chunks(10)
    env.write(chunks)
    env.run()
    env.reset_calls()
    env.write(chunks[:7])  # three chunks removed from the corpus
    report = env.run()

    stale = sorted(c.chunk_id for c in chunks[7:])
    assert report.status == "completed_with_stale_vectors"
    assert report.stale_vector_ids == stale
    assert report.stale_vectors_remaining == 3 and report.stale_vectors_deleted == 0
    assert any("--delete-stale" in note for note in report.notes)
    assert "delete" not in env.methods()
    assert len(env.index.data[NAMESPACE]) == 10  # nothing removed
    assert report.expected_vector_count == 10 and report.count_verified is True


def test_authorized_stale_deletion_removes_exactly_the_stale_ids(env: Env) -> None:
    chunks = make_chunks(10)
    env.write(chunks)
    env.run()
    other_store = NamespaceStore(env.index, "another-namespace", timeout_s=5, max_retries=0)
    other_store.upsert([{"id": "keep", "values": FakeEmbeddings(64).embed_query("x"), "metadata": {"a": "b"}}])
    env.reset_calls()
    env.write(chunks[:6])
    report = env.run(delete_stale=True)

    assert report.status == "completed" and report.stale_vectors_remaining == 0
    assert report.stale_vectors_deleted == 4
    assert env.index.namespace_ids(NAMESPACE) == {c.chunk_id for c in chunks[:6]}
    assert env.index.namespace_ids("another-namespace") == {"keep"}
    deletes = [kw for name, kw in env.index.calls if name == "delete"]
    assert [kw["ids"] for kw in deletes] == [sorted(c.chunk_id for c in chunks[6:])]
    assert all(kw["namespace"] == NAMESPACE and kw["delete_all"] is None for kw in deletes)
    assert report.expected_vector_count == report.observed_vector_count == 6


def test_stale_deletion_happens_only_after_all_upserts_succeed(env: Env) -> None:
    old = make_chunks(8)
    env.write(old)
    env.run()
    env.reset_calls()
    new = old[:4] + [make_chunk(7, i) for i in range(5)]  # 4 stale, 5 new
    env.write(new)
    env.run(delete_stale=True)
    order = env.methods()
    assert order.index("delete") > max(i for i, m in enumerate(order) if m == "upsert")


def test_embedding_failure_writes_and_deletes_nothing(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS), embeddings=FakeEmbeddings(64, error=TimeoutError()))
    # Seed the namespace as if a previous corpus had been indexed.
    NamespaceStore(env.index, NAMESPACE, timeout_s=5, max_retries=0).upsert(
        [{"id": "stale-1", "values": [1.0], "metadata": {"x": "y"}}]
    )
    env.reset_calls()
    env.write(make_chunks(6))
    report = env.run(delete_stale=True)

    assert report.status == "failed" and "did not respond" in (report.error or "")
    assert "upsert" not in env.methods() and "delete" not in env.methods()
    assert env.index.namespace_ids(NAMESPACE) == {"stale-1"}  # untouched


def test_malformed_embedding_response_is_rejected_before_any_write(settings_factory: SettingsFactory) -> None:
    for fake in (FakeEmbeddings(64, drop_one=True), FakeEmbeddings(64, wrong_dimensions=True)):
        env = Env(settings_factory(**RAG_SETTINGS), embeddings=fake)
        env.write(make_chunks(5))
        report = env.run()
        assert report.status == "failed" and report.upserted_ok == 0
        assert "upsert" not in env.methods()


def test_partial_upsert_failure_stops_records_and_deletes_nothing(env: Env) -> None:
    old = make_chunks(10)
    env.write(old)
    env.run()
    env.reset_calls()
    new = old[:3] + make_chunks(250, per_doc=30)[10:]  # 3 old kept, 7 stale, 240 new
    env.write(new)
    env.index.fail_on_call("upsert", 2, UnauthorizedException(status=401, reason="Unauthorized"))
    report = env.run(delete_stale=True)

    assert report.status == "failed" and "credentials" in (report.error or "")
    assert report.upserted_ok == 100
    assert len(report.upsert_failed_ids) == 100
    assert report.upsert_not_attempted == 240 - 200
    assert "delete" not in env.methods()  # nothing is deleted after a partial failure
    assert len(env.index.data[NAMESPACE]) >= 10 + 100  # earlier vectors and first batch retained

    # Recovery: re-running resumes; vectors already written are skipped.
    env.index.faults.clear()
    env.reset_calls()
    resumed = env.run(delete_stale=True)
    assert resumed.status == "completed"
    assert resumed.unchanged_chunks == 3 + 100 and resumed.upserted_ok == 140
    assert env.index.namespace_ids(NAMESPACE) == {c.chunk_id for c in new}


def test_transient_upsert_errors_are_retried(env: Env) -> None:
    env.write(make_chunks(5))
    env.index.fail_on_call("upsert", 1, ServiceException(status=503, reason="Unavailable"))
    report = env.run()
    assert report.status == "completed" and report.upserted_ok == 5
    assert env.index.count("upsert") == 2


@pytest.mark.parametrize(
    "override",
    [{"dimension": 1536}, {"metric": "dotproduct"}, {"ready": False}, {"vector_type": "sparse"}],
)
def test_incompatible_index_aborts_before_embedding_or_writing(
    settings_factory: SettingsFactory, override: dict
) -> None:
    env = Env(settings_factory(**RAG_SETTINGS))
    env.pinecone = FakePinecone(env.index, **override)
    env.write(make_chunks(5))
    report = env.run()
    assert report.status == "failed" and "not usable" in (report.error or "")
    assert env.embeddings.documents_embedded == 0
    assert env.index.calls == []  # not even a read


def test_missing_namespace_setting_aborts_and_never_uses_default_namespace(
    settings_factory: SettingsFactory,
) -> None:
    env = Env(settings_factory(**{**RAG_SETTINGS, "pinecone_namespace": None}))
    env.write(make_chunks(3))
    report = env.run()
    assert report.status == "failed" and "PINECONE_NAMESPACE" in (report.error or "")
    assert env.index.calls == [] and env.embeddings.documents_embedded == 0


@pytest.mark.parametrize("corruption", ["tamper", "report_mismatch", "missing"])
def test_invalid_corpus_aborts_before_touching_pinecone(env: Env, corruption: str) -> None:
    chunks = make_chunks(4)
    if corruption == "tamper":
        chunks[1] = chunks[1].model_copy(update={"text": "changed", "embedding_text": "changed too"})
        env.write(chunks)
    elif corruption == "report_mismatch":
        env.write(chunks)
        (env.settings.artifacts_dir / "ingestion_report.json").write_text(
            json.dumps({"chunk_count": 99}), encoding="utf-8"
        )
    report = env.run()
    assert report.status == "failed" and report.error
    assert env.index.calls == [] and env.embeddings.documents_embedded == 0
    assert json.loads(env.report_path.read_text(encoding="utf-8"))["status"] == "failed"


def test_dry_run_plans_without_embedding_or_writing(env: Env) -> None:
    chunks = make_chunks(10)
    env.write(chunks)
    env.run()
    env.reset_calls()
    env.write(chunks[:8] + [make_chunk(5, 0)])
    before = {k: dict(v) for k, v in env.index.data[NAMESPACE].items()}
    env.report_path.unlink()
    report = env.run(dry_run=True)

    assert report.status == "dry_run" and report.dry_run
    assert report.planned_upserts == 1 and report.unchanged_chunks == 8
    assert len(report.stale_vector_ids) == 2
    assert env.embeddings.documents_embedded == 0
    assert set(env.methods()) <= {"list_paginated", "fetch"}
    assert env.index.data[NAMESPACE] == before
    assert not env.report_path.exists()  # a dry run leaves no files behind


def test_pinecone_count_lag_is_polled_until_consistent(env: Env) -> None:
    env.write(make_chunks(12))
    env.index.stats_lag_calls = 2
    sleeps: list[float] = []
    report = env.run(sleep=sleeps.append, verify_attempts=5, verify_interval_s=2.0)
    assert report.count_verified is True and report.status == "completed"
    assert sleeps == [2.0, 2.0]


def test_unconverged_count_is_reported_honestly_not_as_failure(env: Env) -> None:
    env.write(make_chunks(12))
    env.index.stats_lag_calls = 100
    sleeps: list[float] = []
    report = env.run(sleep=sleeps.append, verify_attempts=3, verify_interval_s=1.0)
    assert report.count_verified is False
    assert (report.observed_vector_count, report.expected_vector_count) == (11, 12)
    assert report.status == "completed" and report.upserted_ok == 12  # the writes did succeed
    assert any("eventually" in note for note in report.notes)
    assert len(sleeps) == 2


def test_report_contains_actual_measurements_and_no_secrets(env: Env) -> None:
    chunks = make_chunks(7)
    env.write(chunks)
    env.run()
    text = env.report_path.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["status"] == "completed"
    assert data["namespace"] == NAMESPACE and data["index_name"] == "test-index"
    assert data["embedding_model"] == "text-embedding-3-small" and data["embedding_dimensions"] == 64
    assert data["chunk_count"] == 7 and data["embedded_chunks"] == 7 and data["upserted_ok"] == 7
    assert data["embedding_tokens_local_count"] == sum(c.token_count for c in chunks)
    assert "not API-reported" in data["embedding_token_basis"]
    assert len(data["chunks_file_sha256"]) == 64 and data["source_corpus_sha256"] == "f" * 64
    assert set(data["timings_s"]) >= {"load_chunks", "validate_index", "plan", "embed", "upsert", "total"}
    assert data["started_at"] <= data["finished_at"]
    assert FAKE_OPENAI_KEY not in text and FAKE_PINECONE_KEY not in text


def test_unexpected_exception_still_writes_a_failed_report_then_propagates(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.write(make_chunks(3))

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("internal bug with secret-ish detail")

    monkeypatch.setattr(pipeline, "plan_indexing", boom)
    with pytest.raises(RuntimeError):
        env.run()
    data = json.loads(env.report_path.read_text(encoding="utf-8"))
    assert data["status"] == "failed" and data["error"] == "Unexpected error: RuntimeError"
    assert "secret-ish" not in json.dumps(data)


# --- command line ---


def fake_report(status: str) -> IndexingReport:
    return IndexingReport(
        status=status, started_at="t", embedding_model="m", embedding_dimensions=1  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [("completed", 0), ("dry_run", 0), ("failed", 1), ("completed_with_stale_vectors", 2)],
)
def test_cli_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], status: str, exit_code: int
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(settings: Settings, **kwargs: Any) -> IndexingReport:
        seen.update(kwargs)
        return fake_report(status)

    monkeypatch.setattr(pipeline, "run_indexing", fake_run)
    monkeypatch.setattr(pipeline, "get_settings", lambda: Settings(_env_file=None))
    assert pipeline.main(["--delete-stale"]) == exit_code
    assert seen == {"delete_stale": True, "dry_run": False}
    assert json.loads(capsys.readouterr().out)["status"] == status


def test_cli_rejects_dry_run_combined_with_delete_stale(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        pipeline.main(["--dry-run", "--delete-stale"])
    assert raised.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err
