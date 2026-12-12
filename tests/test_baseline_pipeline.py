"""Offline tests for the complete mocked Baseline RAG pipeline (no live services)."""

import json
from collections.abc import Callable
from typing import Any

import openai
import pytest
from fakes import FakeChatModel, FakeEmbeddings, FakeIndex, FakePinecone, structured_response
from helpers import FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, RAG_SETTINGS, make_chunk, write_artifacts
from langchain_core.exceptions import ModelRefusalError
from langchain_openai._compat import httpx as sdk_httpx
from pinecone.exceptions import ServiceException

from atlasflow.chunk_store import load_validated_chunks
from atlasflow.config import Settings
from atlasflow.indexing.pipeline import run_indexing
from atlasflow.rag.pipeline import NO_EVIDENCE_ANSWER, answer_question, select_context
from atlasflow.schemas import AnswerResult, LLMAnswer, LLMClaim

SettingsFactory = Callable[..., Settings]
TEXTS = [
    "Audit logs are retained for 365 days on Enterprise plans.",
    "The API allows 600 requests per minute for each workspace.",
    "Single sign-on supports SAML and OpenID Connect providers.",
    "Refunds are available within 14 days of the first purchase.",
    "Webhooks are retried up to five times with exponential backoff.",
    "Slack notifications can be sent to any public channel.",
    "Invoices are issued on the first day of each billing cycle.",
    "Exports can be scheduled daily or weekly as CSV or PDF.",
]


def answer_with(*claims: tuple[str, str], status: str = "answered", **overrides: Any) -> LLMAnswer:
    values: dict[str, Any] = {
        "status": status,
        "answer": "Audit logs are kept for 365 days on Enterprise plans.",
        "claims": [LLMClaim(text=text, chunk_ids=[cid]) for text, cid in claims],
        "limitations": [],
        "conflict_resolved": False,
    }
    values.update(overrides)
    return LLMAnswer(**values)


GOOD = answer_with(("Audit logs are retained for 365 days.", "doc-01:c000"))


class Env:
    def __init__(self, settings: Settings, *, index_corpus: bool = True) -> None:
        self.settings = settings
        self.index = FakeIndex()
        self.embeddings = FakeEmbeddings(64)
        self.chunks = [make_chunk(i + 1, 0, text=t, title=f"Doc {i + 1}") for i, t in enumerate(TEXTS)]
        write_artifacts(settings.artifacts_dir, self.chunks)
        if index_corpus:
            run_indexing(
                settings,
                pinecone_client=FakePinecone(self.index),
                index=self.index,
                embeddings=self.embeddings,
                sleep=lambda s: None,
            )
        self.embeddings.queries.clear()
        self.index.calls.clear()

    def ask(self, question: Any, response: Any = None, **kwargs: Any) -> tuple[AnswerResult, FakeChatModel]:
        model = FakeChatModel(response if response is not None else structured_response(GOOD))
        result = answer_question(
            question,
            settings=self.settings,
            embeddings=self.embeddings,
            index=self.index,
            chat_model=model,
            **kwargs,
        )
        return result, model


@pytest.fixture
def env(settings_factory: SettingsFactory) -> Env:
    return Env(settings_factory(**RAG_SETTINGS))


def test_successful_answer_with_verified_enriched_sources(env: Env) -> None:
    result, model = env.ask("How long are audit logs retained?")
    assert result.error is None and result.status == "answered" and result.mode == "baseline"
    assert result.answer == GOOD.answer
    assert [c.text for c in result.claims] == ["Audit logs are retained for 365 days."]
    (source,) = result.sources
    assert source.chunk_id == "doc-01:c000" and source.doc_title == "Doc 1" and source.filename == "doc-01.md"
    assert source.section_path == ["Doc 1", "Section 0"] and (source.line_start, source.line_end) == (1, 4)
    assert source.text == TEXTS[0]
    assert len(model.invocations) == 1  # one generation call, no extra LLM calls
    assert result.token_usage is not None and result.token_usage.total_tokens == 160
    assert {"retrieval", "generation", "citation_validation", "total"} <= set(result.timings_ms)


def test_retrieval_results_and_context_selection_are_exposed_for_debugging(env: Env) -> None:
    result, model = env.ask("How long are audit logs retained?")
    assert len(result.retrieved) == len(TEXTS)  # all hits (fewer than DENSE_TOP_K=15 exist)
    assert result.retrieved[0].chunk_id == "doc-01:c000"
    assert result.context_chunk_ids == [h.chunk_id for h in result.retrieved[:6]]  # FINAL_CONTEXT_K=6
    prompt = model.invocations[0][1].content
    for chunk_id in result.context_chunk_ids:
        assert f'id="{chunk_id}"' in prompt
    excluded = {h.chunk_id for h in result.retrieved[6:]}
    assert excluded and not any(f'id="{chunk_id}"' in prompt for chunk_id in excluded)


def test_final_context_k_is_configurable(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=2))
    result, model = env.ask("audit logs")
    assert len(result.context_chunk_ids) == 2
    assert model.invocations[0][1].content.count("<evidence_chunk") == 2


def test_select_context_takes_top_ranked_hits(env: Env) -> None:
    result, _ = env.ask("audit logs")
    assert select_context(result.retrieved, 3) == result.retrieved[:3]
    assert select_context([], 3) == []


def test_prompt_uses_canonical_text_not_pinecone_metadata(env: Env) -> None:
    env.index.data["test-ns"]["doc-01:c000"]["metadata"]["text"] = "TAMPERED"
    _, model = env.ask("audit logs retained")
    prompt = model.invocations[0][1].content
    assert TEXTS[0] in prompt and "TAMPERED" not in prompt


def test_no_evidence_abstains_without_calling_the_generation_model(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS), index_corpus=False)  # chunks exist locally only
    result, model = env.ask("What is the meaning of life?")
    assert result.status == "insufficient" and result.answer == NO_EVIDENCE_ANSWER
    assert result.error is None and result.sources == [] and result.claims == []
    assert result.limitations and result.retrieved == []
    assert model.invocations == [] and model.structured_output_calls == []


@pytest.mark.parametrize("question", ["", "   ", "\n\n", None, 123, ["list"], "x" * 1001])
def test_invalid_input_is_rejected_before_any_external_call(env: Env, question: Any) -> None:
    result, model = env.ask(question)
    assert result.status is None and result.answer == "" and result.error is not None
    assert result.error.kind == "invalid_input"
    assert env.embeddings.queries == [] and env.index.calls == [] and model.invocations == []


def test_question_is_normalized_and_recorded(env: Env) -> None:
    result, _ = env.ask("  audit\x00logs?  ")
    assert result.question == "audit logs?"


def test_retrieval_service_failure_returns_safe_error_and_skips_generation(env: Env) -> None:
    env.index.fail_on_call("query", 1, ServiceException(status=503), times=3)
    result, model = env.ask("audit logs")
    assert result.status is None and result.error is not None and result.error.kind == "retrieval_failed"
    assert "Pinecone" in result.error.message and "retrieval" in result.error.message.lower()
    assert model.invocations == []


def test_embedding_failure_returns_retrieval_error(env: Env) -> None:
    env.embeddings.error = TimeoutError()
    result, model = env.ask("audit logs")
    assert result.error is not None and result.error.kind == "retrieval_failed"
    assert "did not respond" in result.error.message and model.invocations == []


def test_malformed_embedding_returns_retrieval_error(env: Env) -> None:
    env.embeddings.wrong_dimensions = True
    result, _ = env.ask("audit logs")
    assert result.error is not None and result.error.kind == "retrieval_failed"


def test_out_of_date_index_is_reported_not_treated_as_missing_knowledge(env: Env) -> None:
    write_artifacts(
        env.settings.artifacts_dir, [make_chunk(i + 20, 0, text=f"New text {i}", title=f"New {i}") for i in range(3)]
    )
    result, model = env.ask("audit logs")
    assert result.error is not None and result.error.kind == "index_out_of_date"
    assert result.status is None and model.invocations == []


def test_stale_vectors_are_excluded_and_surface_as_a_warning(env: Env) -> None:
    ghost = env.index.data["test-ns"]["doc-01:c000"]
    env.index.data["test-ns"]["gone-doc:c000"] = {"values": ghost["values"], "metadata": dict(ghost["metadata"])}
    result, _ = env.ask("audit logs retained")
    assert result.error is None
    assert any("excluded" in w for w in result.warnings)
    assert "gone-doc:c000" not in result.context_chunk_ids


def test_missing_local_chunks_return_a_safe_error(env: Env) -> None:
    (env.settings.artifacts_dir / "chunks.jsonl").unlink()
    result, _ = env.ask("audit logs")
    assert result.error is not None and result.error.kind == "knowledge_base_unavailable"
    assert str(env.settings.artifacts_dir) not in result.error.message  # no filesystem details


def test_missing_credentials_give_generic_configuration_error(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS))
    no_keys = settings_factory(**{**RAG_SETTINGS, "openai_api_key": None})
    result = answer_question("audit logs", settings=no_keys, index=env.index, chunks=load_validated_chunks(no_keys.artifacts_dir))
    assert result.error is not None and result.error.kind == "configuration"
    assert "OPENAI_API_KEY" not in result.error.message  # no internal configuration details


@pytest.mark.parametrize(
    "response",
    [
        ModelRefusalError("no"),
        structured_response(None, parsing_error=ValueError("bad")),
        structured_response(None, finish_reason="length"),
        structured_response(None),
        openai.RateLimitError("x", response=sdk_httpx.Response(429, request=sdk_httpx.Request("POST", "https://x")), body=None),
        RuntimeError("boom"),
    ],
)
def test_generation_failures_never_invent_an_answer(env: Env, response: Any) -> None:
    result, model = env.ask("audit logs", response)
    assert result.status is None and result.answer == ""
    assert result.error is not None and result.error.kind == "generation_failed"
    assert result.claims == [] and result.sources == []
    assert result.retrieved  # retrieval results are still available for debugging
    assert len(model.invocations) == 1  # no hidden retries


def test_fabricated_citation_fails_safely_and_withholds_the_answer(env: Env) -> None:
    bad = answer_with(("Audit logs are retained for 365 days.", "doc-99:c999"))
    result, _ = env.ask("audit logs", structured_response(bad))
    assert result.status is None and result.answer == "" and result.sources == [] and result.claims == []
    assert result.error is not None and result.error.kind == "citation_validation_failed"
    assert any("doc-99:c999" in d for d in result.error.details)
    assert "withheld" in result.error.message
    assert result.token_usage is not None  # the failed attempt's cost is still reported


def test_citing_a_retrieved_chunk_outside_the_context_window_fails(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=1))
    outside = answer_with(("Refunds take 14 days.", "doc-04:c000"))  # retrieved, but not given to the model
    result, _ = env.ask("audit logs", structured_response(outside))
    assert result.error is not None and result.error.kind == "citation_validation_failed"


def test_missing_citation_fails_safely(env: Env) -> None:
    uncited = answer_with(("Audit logs are retained for 365 days.", ""))
    result, _ = env.ask("audit logs", structured_response(uncited))
    assert result.error is not None and result.error.kind == "citation_validation_failed"


@pytest.mark.parametrize("status", ["partial", "insufficient", "ambiguous", "conflicting"])
def test_all_evidence_statuses_are_passed_through(env: Env, status: str) -> None:
    llm = answer_with(
        ("Audit logs are retained for 365 days.", "doc-01:c000"),
        status=status,
        limitations=["The plan tier is not stated."],
        conflict_resolved=status == "conflicting",
    )
    result, _ = env.ask("audit logs", structured_response(llm))
    assert result.error is None and result.status == status
    assert result.limitations == ["The plan tier is not stated."]
    assert result.conflict_resolved is (status == "conflicting")


def test_abstaining_answer_without_claims_is_accepted(env: Env) -> None:
    llm = answer_with(status="insufficient", answer="The knowledge base does not say.", limitations=["No evidence."])
    result, _ = env.ask("what is the CEO's favorite color?", structured_response(llm))
    assert result.error is None and result.status == "insufficient" and result.sources == []


def test_unknown_mode_is_rejected(env: Env) -> None:
    with pytest.raises(ValueError):
        answer_question("q", mode="turbo", settings=env.settings)  # type: ignore[arg-type]


def test_baseline_result_carries_no_adaptive_diagnostics(env: Env) -> None:
    result, _ = env.ask("audit logs")
    assert result.mode == "baseline" and result.diagnostics is None


def test_result_is_serializable_and_exposes_no_secrets_or_configuration(env: Env) -> None:
    result, _ = env.ask("audit logs")
    payload = result.model_dump_json()
    json.loads(payload)
    for secret in (FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, "test-index", "test-chat-model"):
        assert secret not in payload


def test_error_results_expose_no_secrets_or_internal_configuration(env: Env) -> None:
    env.index.fail_on_call("query", 1, ServiceException(status=503), times=3)
    result, _ = env.ask("audit logs")
    payload = result.model_dump_json()
    for secret in (FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, "test-index", "test-ns"):
        assert secret not in payload
