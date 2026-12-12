"""Offline tests for CLI argument handling and output rendering."""

from typing import Any

import pytest
from helpers import make_chunk

from atlasflow import cli
from atlasflow.config import Settings
from atlasflow.errors import ExternalServiceError
from atlasflow.retrieval.dense import DenseRetrievalResult
from atlasflow.schemas import (
    AnswerResult,
    PipelineError,
    RetrievedChunk,
    SourceCitation,
    TokenUsage,
    VerifiedClaim,
)


def retrieved(count: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(rank=i + 1, score=0.9 - i * 0.1, chunk=make_chunk(1, i, text=f"Evidence text {i}.\nSecond line."))
        for i in range(count)
    ]


def success_result() -> AnswerResult:
    hits = retrieved()
    return AnswerResult(
        question="How long are logs kept?",
        mode="baseline",
        status="partial",
        answer="Logs are kept for 365 days.",
        claims=[VerifiedClaim(text="365 days.", chunk_ids=["doc-01:c000"])],
        sources=[
            SourceCitation(
                chunk_id="doc-01:c000",
                doc_id="doc-01",
                doc_title="Document 1",
                filename="doc-01.md",
                section_path=["Document 1", "Section 0"],
                line_start=1,
                line_end=4,
                text="x",
            )
        ],
        limitations=["The plan tier is not stated."],
        retrieved=hits,
        context_chunk_ids=[h.chunk_id for h in hits[:2]],
        warnings=["1 retrieved vector(s) did not match the current knowledge base and were excluded."],
        token_usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
        timings_ms={"retrieval": 12.5, "total": 40.0},
    )


def error_result() -> AnswerResult:
    return AnswerResult(
        question="q",
        mode="baseline",
        status=None,
        answer="",
        error=PipelineError(kind="citation_validation_failed", message="Withheld.", details=["claim 1 cites 'x'"]),
    )


def test_answer_rendering_shows_status_answer_sources_and_limitations() -> None:
    text = cli.format_answer(success_result())
    assert "Status: partial" in text
    assert "Logs are kept for 365 days." in text
    assert "[1] Document 1 (doc-01.md) > Document 1 > Section 0, lines 1-4  <doc-01:c000>" in text
    assert "Limitations:\n  - The plan tier is not stated." in text
    assert "Warning: 1 retrieved vector(s)" in text
    assert "Retrieval debug" not in text and "Timings" not in text


def test_debug_rendering_shows_retrieved_chunks_scores_and_context_markers() -> None:
    text = cli.format_answer(success_result(), debug=True)
    assert "3 retrieved, 2 given to the model" in text
    assert "*  1. score=0.9000  doc-01:c000  Document 1 > Document 1 > Section 0" in text
    assert "*  2. score=0.8000  doc-01:c001" in text
    assert "   3. score=0.7000  doc-01:c002" in text  # not in the model's context: no marker
    assert "Tokens: input=100 output=20 total=120" in text
    assert "retrieval=12.5" in text and "365 days." in text


def test_error_rendering_never_shows_an_answer() -> None:
    text = cli.format_answer(error_result())
    assert "Error [citation_validation_failed]: Withheld." in text
    assert "Status:" not in text and "Answer:" not in text and "claim 1" not in text
    assert "claim 1 cites 'x'" in cli.format_answer(error_result(), debug=True)


def test_retrieval_rendering() -> None:
    text = cli.format_retrieval(retrieved(2), stale=1)
    assert "not confidence" in text
    assert "1. score=0.9000  doc-01:c000  [current]  Document 1 > Document 1 > Section 0  (lines 1-4)" in text
    assert "Evidence text 0. Second line." in text  # snippet is single-line
    assert "1 stale or unknown vector(s) were excluded" in text
    assert "Second line.\n" in cli.format_retrieval(retrieved(1), full_text=True) or "Second line." in cli.format_retrieval(retrieved(1), full_text=True)


def test_ask_command_calls_the_baseline_pipeline(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[tuple[str, str]] = []

    def fake_answer(question: str, mode: str = "baseline", **kwargs: Any) -> AnswerResult:
        calls.append((question, mode))
        return success_result()

    monkeypatch.setattr("atlasflow.rag.pipeline.answer_question", fake_answer)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    assert cli.main(["ask", "How long are logs kept?", "--debug"]) == 0
    assert calls == [("How long are logs kept?", "baseline")]
    out = capsys.readouterr().out
    assert "Status: partial" in out and "Retrieval debug" in out


def test_ask_command_exit_code_reflects_errors_but_not_abstentions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("atlasflow.rag.pipeline.answer_question", lambda *a, **k: error_result())
    assert cli.main(["ask", "q"]) == 1
    abstention = success_result().model_copy(update={"status": "insufficient"})
    monkeypatch.setattr("atlasflow.rag.pipeline.answer_question", lambda *a, **k: abstention)
    assert cli.main(["ask", "q"]) == 0
    capsys.readouterr()


def test_retrieve_command_validates_input_and_prints_hits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    seen: list[str] = []

    def fake_retrieve(query: str, settings: Settings, **kwargs: Any) -> DenseRetrievalResult:
        seen.append(query)
        return DenseRetrievalResult(hits=retrieved(2), stale_chunk_ids=[], raw_match_count=2)

    monkeypatch.setattr("atlasflow.retrieval.dense.retrieve_dense", fake_retrieve)
    assert cli.main(["retrieve", "  audit logs  "]) == 0
    assert seen == ["audit logs"]
    assert "Retrieved 2 chunk(s)" in capsys.readouterr().out
    assert cli.main(["retrieve", "   "]) == 1
    assert "invalid_input" in capsys.readouterr().out and len(seen) == 1


def test_operator_errors_are_printed_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    def failing(*args: Any, **kwargs: Any) -> None:
        raise ExternalServiceError("Pinecone", "query vectors", "timeout")

    monkeypatch.setattr("atlasflow.retrieval.dense.retrieve_dense", failing)
    assert cli.main(["retrieve", "audit logs"]) == 1
    assert "Pinecone did not respond in time" in capsys.readouterr().err


def test_invalid_configuration_is_reported_by_field_name_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DENSE_TOP_K", "not-a-number")
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    assert cli.main(["ask", "q"]) == 2
    err = capsys.readouterr().err
    assert "dense_top_k" in err and "not-a-number" not in err


def test_only_the_baseline_mode_can_be_requested() -> None:
    with pytest.raises(SystemExit):
        cli.main(["ask", "q", "--mode", "adaptive"])
