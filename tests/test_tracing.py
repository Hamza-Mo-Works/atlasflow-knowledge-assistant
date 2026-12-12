"""Offline tests for optional LangSmith tracing and feedback (a recording client; no network).

Covers: tracing off by default and fully inert, failures isolated from answers, the real root run ID,
replayed stages, metadata, redaction, and feedback association / duplicate prevention.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from chat_env import (
    ENTERPRISE_QUESTION,
    FOLLOW_UP,
    GROWTH_QUESTION,
    LIMITS_DEFAULTS,
    ChatEnv,
    llm_answer,
    previous_exchange,
    reply,
    resolved,
)
from fakes import RecordingLangSmithClient
from helpers import FAKE_OPENAI_KEY, RAG_SETTINGS, make_assessment
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langsmith import utils as ls_utils
from langsmith.utils import tracing_is_enabled

from atlasflow import chat, tracing
from atlasflow.config import Settings
from atlasflow.schemas import ChatTurn

SettingsFactory = Callable[..., Settings]
LS_KEY = "ls-test-FAKE-0123456789"


@pytest.fixture
def traced(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS, langsmith_tracing=True, langsmith_api_key=LS_KEY, langsmith_project="test-project")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> object:
    recording = RecordingLangSmithClient.create()
    monkeypatch.setattr(tracing, "get_client", lambda settings: recording)
    return recording


def adaptive_scripts(**overrides: object) -> dict:
    values: dict = {
        "resolutions": [reply(resolved())],
        "assessments": [reply(make_assessment())],
        "answers": [reply(llm_answer(LIMITS_DEFAULTS))],
    }
    values.update(overrides)
    return values


def run_adaptive_follow_up(settings: Settings, **overrides: object) -> ChatTurn:
    turn, _ = ChatEnv(settings).turn(FOLLOW_UP, previous_exchange(), "adaptive", **adaptive_scripts(**overrides))
    return turn


# --- disabled / misconfigured: inert ---


def test_tracing_is_off_by_default_and_creates_no_client(
    settings_factory: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(settings: Settings) -> None:
        raise AssertionError("a LangSmith client was created while tracing is disabled")

    monkeypatch.setattr(tracing, "get_client", forbidden)
    turn = run_adaptive_follow_up(settings_factory(**RAG_SETTINGS))
    assert turn.kind == "answer"
    assert turn.trace.status == "disabled" and turn.trace.run_id is None and turn.trace.project is None


def test_disabled_tracing_overrides_ambient_environment_tracing(
    settings_factory: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    ls_utils.get_env_var.cache_clear()  # LangSmith caches environment reads
    try:
        settings = settings_factory(langsmith_tracing=False)
        assert tracing_is_enabled()  # the ambient environment alone WOULD trace
        with tracing.request_trace(settings, inputs={}, metadata={}) as handle:
            assert not tracing_is_enabled()  # ...but this request is forced off: no LangSmith network call
            assert handle.run_id is None
    finally:
        ls_utils.get_env_var.cache_clear()


def test_tracing_requested_without_a_key_stays_off_and_answers(
    settings_factory: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracing, "get_client", lambda s: pytest.fail("no client without a key"))
    settings = settings_factory(**RAG_SETTINGS, langsmith_tracing=True)
    assert tracing.tracing_state(settings) == "misconfigured"
    turn = run_adaptive_follow_up(settings)
    assert turn.kind == "answer" and turn.trace.run_id is None


# --- enabled: root run, replayed stages, metadata ---


def test_one_root_run_with_the_real_run_id_and_the_replayed_stages(traced: Settings, client) -> None:
    turn = run_adaptive_follow_up(traced)
    names = client.names()
    assert names[0] == tracing.ROOT_RUN_NAME and names.count(tracing.ROOT_RUN_NAME) == 1
    root = client.created[0]
    assert turn.trace.status == "enabled" and turn.trace.project == "test-project"
    assert turn.trace.run_id == str(root["id"])  # feedback is attached to this exact run
    for stage in (
        "dense_retrieval",
        "bm25_retrieval",
        "rank_fusion",
        "reranking",
        "evidence_selection",
        "context_assembly",
        "citation_validation",
    ):
        assert names.count(stage) == 1, stage
    assert all(str(run["parent_run_id"]) == str(root["id"]) for run in client.created[1:])
    assert "conversation_resolution" not in names  # the model-backed resolution is traced live by LangChain


def test_standalone_questions_still_record_a_resolution_stage(traced: Settings, client) -> None:
    ChatEnv(traced).turn(
        GROWTH_QUESTION, (), "baseline", answers=[reply(llm_answer(LIMITS_DEFAULTS))]
    )
    names = client.names()
    assert {"conversation_resolution", "retrieval", "citation_validation"} <= set(names)
    assert "bm25_retrieval" not in names  # Baseline never runs the Adaptive stages


def test_a_retry_is_visible_in_the_trace(traced: Settings, client) -> None:
    retry = make_assessment(
        evidence_status="partial", needs_retry=True, rewritten_query="Enterprise audit event history retention"
    )
    run_adaptive_follow_up(traced, assessments=[reply(retry), reply(make_assessment())])
    names = client.names()
    assert "retrieval_retry" in names
    assert "retry_dense_retrieval" in names and "retry_reranking" in names


def test_root_run_metadata_and_outputs(traced: Settings, client) -> None:
    turn = run_adaptive_follow_up(traced)
    final = client.updated[-1]
    assert final["run_id"] == turn.trace.run_id
    metadata = final["extra"]["metadata"]
    assert metadata["rag_mode"] == "adaptive"
    assert metadata["original_question"] == FOLLOW_UP
    assert metadata["resolved_question"] == ENTERPRISE_QUESTION
    assert metadata["resolution_outcome"] == "resolved"
    assert metadata["response_status"] == "answered"
    assert metadata["selected_chunk_ids"] and metadata["retrieved_chunk_ids"]
    assert metadata["retry_count"] == 0 and metadata["rerank_fallback"] is False
    assert metadata["chat_model"] == "test-chat-model" and metadata["embedding_model"] == "text-embedding-3-small"
    assert metadata["corpus_sha256"] and metadata["total_tokens"] == 390
    assert final["outputs"]["status"] == "answered" and final["outputs"]["answer"]


def test_unreported_token_usage_is_recorded_as_unavailable_not_zero(traced: Settings, client) -> None:
    run_adaptive_follow_up(traced, answers=[reply(llm_answer(LIMITS_DEFAULTS), usage=None)])
    metadata = client.updated[-1]["extra"]["metadata"]
    assert metadata["output_tokens"] == "unavailable" or metadata["total_tokens"] != 0
    assert metadata["token_usage_complete"] is False


def test_langchain_model_calls_nest_under_the_root_run(traced: Settings, client) -> None:
    with tracing.request_trace(traced, inputs={}, metadata={}) as handle:
        FakeListChatModel(responses=["ok"]).invoke("hi", config={"run_name": "grounded_generation"})
        root_id = handle.run_id
    llm_runs = [run for run in client.created if run["name"] == "grounded_generation"]
    assert len(llm_runs) == 1 and str(llm_runs[0]["parent_run_id"]) == root_id


def test_configured_secrets_are_redacted_from_trace_payloads(traced: Settings, client) -> None:
    question = f"My key is {FAKE_OPENAI_KEY}. {GROWTH_QUESTION}"
    ChatEnv(traced).turn(question, (), "baseline", answers=[reply(llm_answer(LIMITS_DEFAULTS))])
    payload = json.dumps([client.created, client.updated], default=str)
    assert FAKE_OPENAI_KEY not in payload and LS_KEY not in payload
    assert tracing.make_redactor([FAKE_OPENAI_KEY])({"a": [f"x {FAKE_OPENAI_KEY}"]}) == {"a": [f"x {tracing.REDACTED}"]}


# --- failure isolation ---


def test_a_client_that_cannot_be_built_does_not_break_the_answer(
    traced: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(settings: Settings) -> None:
        raise RuntimeError("cannot build client")

    monkeypatch.setattr(tracing, "get_client", unavailable)
    turn = run_adaptive_follow_up(traced)
    assert turn.kind == "answer" and turn.result is not None and turn.result.status == "answered"
    assert turn.trace.status == "unavailable" and turn.trace.run_id is None  # no invented run ID


def test_a_langsmith_outage_during_the_request_does_not_break_the_answer(
    traced: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    outage = RecordingLangSmithClient.create(fail_runs=True)
    monkeypatch.setattr(tracing, "get_client", lambda settings: outage)
    turn = run_adaptive_follow_up(traced)
    assert turn.kind == "answer" and turn.result is not None and turn.result.answer
    assert turn.trace.run_id is None or turn.trace.status in ("enabled", "unavailable")


# --- feedback ---


def test_feedback_goes_to_the_root_run_and_is_not_duplicated(traced: Settings, client) -> None:
    turn = run_adaptive_follow_up(traced)
    recorded: dict[str, chat.FeedbackRecord] = {}
    first = chat.submit_feedback(traced, turn, "up", "  Clear   answer \n", recorded)
    assert first is not None and first.destination == "langsmith" and first.comment == "Clear answer"
    recorded[turn.turn_id] = first
    assert chat.submit_feedback(traced, turn, "down", "again", recorded) is None  # duplicate submission ignored
    assert len(client.feedback) == 1
    sent = client.feedback[0]
    assert sent["run_id"] == turn.trace.run_id and sent["key"] == tracing.FEEDBACK_KEY
    assert sent["score"] == 1 and sent["comment"] == "Clear answer"
    assert sent["session_id"] == client.project_id


def test_thumbs_down_scores_zero(traced: Settings, client) -> None:
    turn = run_adaptive_follow_up(traced)
    record = chat.submit_feedback(traced, turn, "down", None, {})
    assert record is not None and client.feedback[0]["score"] == 0 and client.feedback[0]["comment"] is None


def test_feedback_is_session_only_when_tracing_is_off(settings_factory: SettingsFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "get_client", lambda s: pytest.fail("no LangSmith call expected"))
    settings = settings_factory(**RAG_SETTINGS)
    turn = run_adaptive_follow_up(settings)
    record = chat.submit_feedback(settings, turn, "up", "fine", {})
    assert record is not None and record.destination == "session_only"  # never claims a remote submission


def test_failed_feedback_is_reported_as_not_sent_and_keeps_the_answer(
    traced: Settings, client, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = run_adaptive_follow_up(traced)  # traced with the recording client; then feedback hits a broken one
    broken = RecordingLangSmithClient.create(fail_feedback=True)
    monkeypatch.setattr(tracing, "get_client", lambda settings: broken)
    record = chat.submit_feedback(traced, turn, "up", None, {})
    assert record is not None and record.destination == "langsmith_failed"
    assert turn.kind == "answer" and turn.result is not None  # the generated answer is untouched


def test_feedback_comments_are_cleaned_and_bounded() -> None:
    assert chat.clean_comment(None) is None and chat.clean_comment("   \n ") is None
    assert chat.clean_comment("a\x00b\x07c") == "a b c"
    assert len(chat.clean_comment("x" * 1000) or "") == chat.FEEDBACK_COMMENT_MAX_CHARS


def test_the_production_client_is_built_with_redaction_and_without_runtime_info(
    traced: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``get_client`` configures the real SDK client safely (checked against a stand-in class: no real client)."""
    captured: dict = {}

    class StandInClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("langsmith.Client", StandInClient)
    tracing._build_client(traced)  # ``traced`` already holds the fake OpenAI / Pinecone / LangSmith keys
    assert captured["api_key"] == LS_KEY
    assert captured["omit_traced_runtime_info"] is True
    assert captured["timeout_ms"] == (30000, 30000)  # bounded by REQUEST_TIMEOUT_S
    payload = {"messages": [f"Authorization: Bearer {FAKE_OPENAI_KEY}", {"nested": [LS_KEY]}]}
    cleaned = json.dumps(captured["anonymizer"](payload))
    assert FAKE_OPENAI_KEY not in cleaned and LS_KEY not in cleaned and tracing.REDACTED in cleaned


# --- regional endpoint (regression: an EU LANGSMITH_ENDPOINT kept in .env was ignored, traces went to the US API) ---

EU_ENDPOINT = "https://eu.api.smith.langchain.com"


def build_client_kwargs(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The keyword arguments ``_build_client`` hands to ``langsmith.Client`` (a stand-in: no real client)."""
    captured: dict = {}

    class StandInClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("langsmith.Client", StandInClient)
    tracing._build_client(settings)
    return captured


def test_the_client_is_given_the_configured_endpoint(
    settings_factory: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = settings_factory(
        **RAG_SETTINGS, langsmith_tracing=True, langsmith_api_key=LS_KEY, langsmith_endpoint=EU_ENDPOINT
    )
    assert build_client_kwargs(settings, monkeypatch)["api_url"] == EU_ENDPOINT


def test_without_a_configured_endpoint_the_sdk_default_stays_in_charge(
    traced: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert build_client_kwargs(traced, monkeypatch)["api_url"] is None


def test_an_endpoint_that_exists_only_in_dotenv_reaches_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root cause: pydantic-settings reads .env but never exports it, and the SDK only reads os.environ."""
    for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / "test.env"  # a temporary file; the project's real .env is never read
    env_file.write_text(f"LANGSMITH_ENDPOINT={EU_ENDPOINT}", encoding="utf-8")
    settings = Settings(_env_file=str(env_file), langsmith_tracing=True, langsmith_api_key=LS_KEY, tokenizer="approx")
    assert settings.langsmith_endpoint == EU_ENDPOINT
    assert "LANGSMITH_ENDPOINT" not in os.environ
    ls_utils.get_env_var.cache_clear()  # LangSmith caches environment reads
    try:
        assert ls_utils.get_api_url(None) == "https://api.smith.langchain.com"  # what the SDK alone would have used
    finally:
        ls_utils.get_env_var.cache_clear()
    assert build_client_kwargs(settings, monkeypatch)["api_url"] == EU_ENDPOINT


def test_no_run_falls_back_to_the_sdk_default_client(
    traced: Settings, client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root, replayed and LangChain-traced runs all use the one configured client, so all share its endpoint."""
    fallbacks: list[str] = []

    def default_client(*args: object, **kwargs: object) -> object:
        fallbacks.append("the SDK's default client was requested")
        return client  # never build a real client here

    # Both ``RunTree.client`` (client missing) and LangChain's ``get_client`` resolve through this function.
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", default_client)
    with tracing.request_trace(traced, inputs={}, metadata={}) as handle:
        FakeListChatModel(responses=["ok"]).invoke("hi", config={"run_name": "grounded_generation"})
        root_id = handle.run_id
    turn = run_adaptive_follow_up(traced)  # a full request: root run plus the replayed stage runs
    assert fallbacks == []
    assert any(r["name"] == "grounded_generation" and str(r["parent_run_id"]) == root_id for r in client.created)
    assert turn.trace.run_id is not None and "dense_retrieval" in client.names()
