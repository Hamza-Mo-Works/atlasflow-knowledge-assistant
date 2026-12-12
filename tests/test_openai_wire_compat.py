"""Wire-level compatibility of the real LangChain/OpenAI clients with this project's use.

The REAL ``ChatOpenAI`` / ``OpenAIEmbeddings`` objects built by ``atlasflow.clients`` are
pointed at an in-memory HTTP transport (no sockets, no network), so the request bodies the
installed SDK versions would send, and how they parse canned replies, are checked offline.
"""

import base64
import json
from array import array
from collections.abc import Callable
from typing import Any

import pytest
from helpers import RAG_SETTINGS, make_chunk
from langchain_openai._compat import httpx as sdk_httpx

from atlasflow import clients
from atlasflow.config import Settings
from atlasflow.embedding import embed_documents, embed_query
from atlasflow.errors import ExternalServiceError
from atlasflow.rag.generation import GenerationError, generate_answer
from atlasflow.schemas import LLMAnswer, LLMClaim, RetrievedChunk

SettingsFactory = Callable[..., Settings]
DIMENSIONS = 64

ANSWER = LLMAnswer(
    status="answered",
    answer="Audit logs are kept for 365 days.",
    claims=[LLMClaim(text="Logs are kept 365 days.", chunk_ids=["doc-01:c000"])],
    limitations=[],
    conflict_resolved=False,
)


class FakeOpenAIServer:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.chat_reply: Callable[[dict[str, Any]], sdk_httpx.Response] = self.completion()

    @staticmethod
    def completion(content: str | None = None, *, finish: str = "stop", refusal: str | None = None):
        body = ANSWER.model_dump_json() if content is None else content

        def reply(request_json: dict[str, Any]) -> sdk_httpx.Response:
            message = {"role": "assistant", "content": None if refusal else body, "refusal": refusal}
            return sdk_httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": request_json["model"],
                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
                },
            )

        return reply

    def handler(self, request: sdk_httpx.Request) -> sdk_httpx.Response:
        payload = json.loads(request.content)
        self.requests.append((request.url.path, payload))
        assert request.headers["authorization"].startswith("Bearer ")
        if request.url.path.endswith("/embeddings"):
            inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
            data = []
            for i, _ in enumerate(inputs):
                vector = [float(i + 1)] * payload.get("dimensions", DIMENSIONS)
                embedding: Any = vector
                if payload.get("encoding_format") == "base64":
                    embedding = base64.b64encode(array("f", vector).tobytes()).decode()
                data.append({"object": "embedding", "index": i, "embedding": embedding})
            return sdk_httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": data,
                    "model": payload["model"],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                },
            )
        if request.url.path.endswith("/chat/completions"):
            return self.chat_reply(payload)
        return sdk_httpx.Response(404, json={"error": {"message": "unexpected path"}})


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeOpenAIServer:
    fake = FakeOpenAIServer()
    transport = sdk_httpx.MockTransport(fake.handler)
    for name in ("ChatOpenAI", "OpenAIEmbeddings"):
        real = getattr(clients, name)
        monkeypatch.setattr(
            clients, name, lambda real=real, **kwargs: real(http_client=sdk_httpx.Client(transport=transport), **kwargs)
        )
    return fake


@pytest.fixture
def settings(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS, api_max_retries=0, answer_max_output_tokens=777)


@pytest.fixture
def evidence() -> list[RetrievedChunk]:
    return [RetrievedChunk(rank=1, score=0.9, chunk=make_chunk(1, 0, text="Logs are kept 365 days."))]


def test_embedding_requests_use_configured_model_and_dimensions(server: FakeOpenAIServer, settings: Settings) -> None:
    embeddings = clients.get_embeddings(settings)
    vectors = embed_documents(embeddings, ["alpha", "beta"], dimensions=DIMENSIONS, batch_size=64)
    query = embed_query(embeddings, "gamma", dimensions=DIMENSIONS)
    assert [len(v) for v in vectors] == [DIMENSIONS, DIMENSIONS] and len(query) == DIMENSIONS
    assert vectors[0][0] == 1.0 and vectors[1][0] == 2.0  # order preserved
    (docs_path, docs_body), (_, query_body) = server.requests
    assert docs_path.endswith("/embeddings")
    assert docs_body["model"] == "text-embedding-3-small" and docs_body["dimensions"] == DIMENSIONS
    assert docs_body["input"] == ["alpha", "beta"]  # raw text, not client-side token IDs
    assert query_body["input"] in ("gamma", ["gamma"])


def test_chat_request_uses_native_structured_output_and_bounded_tokens(
    server: FakeOpenAIServer, settings: Settings, evidence: list[RetrievedChunk]
) -> None:
    result = generate_answer("How long are logs kept?", evidence, settings)
    (path, body) = server.requests[0]
    assert path.endswith("/chat/completions")
    assert body["model"] == "test-chat-model"
    assert body["max_completion_tokens"] == 777
    assert "temperature" not in body and "max_tokens" not in body
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["name"] == "LLMAnswer"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "doc-01:c000" in body["messages"][1]["content"]
    assert result.answer == ANSWER
    assert (result.usage.input_tokens, result.usage.output_tokens) == (120, 40)


def test_refusal_is_reported_as_a_generation_failure(
    server: FakeOpenAIServer, settings: Settings, evidence: list[RetrievedChunk]
) -> None:
    server.chat_reply = server.completion(refusal="I can't help with that.")
    with pytest.raises(GenerationError) as raised:
        generate_answer("q", evidence, settings)
    assert raised.value.kind == "refusal"


@pytest.mark.parametrize(
    ("content", "finish", "kind"),
    [
        ('{"status": "answered", "answ', "length", "truncated"),
        ('{"status": "definitely-not-a-status"}', "stop", "malformed_output"),
        ("this is not json", "stop", "malformed_output"),
        ("", "content_filter", "refusal"),
    ],
)
def test_truncated_malformed_and_filtered_replies_fail_safely(
    server: FakeOpenAIServer,
    settings: Settings,
    evidence: list[RetrievedChunk],
    content: str,
    finish: str,
    kind: str,
) -> None:
    server.chat_reply = server.completion(content, finish=finish)
    with pytest.raises(GenerationError) as raised:
        generate_answer("q", evidence, settings)
    assert raised.value.kind == kind


@pytest.mark.parametrize(("status", "kind"), [(401, "authentication"), (429, "rate_limit"), (500, "service")])
def test_http_errors_are_classified(
    server: FakeOpenAIServer, settings: Settings, evidence: list[RetrievedChunk], status: int, kind: str
) -> None:
    server.chat_reply = lambda _: sdk_httpx.Response(
        status, json={"error": {"message": "Incorrect API key provided: sk-test-FAKE-openai-secret-0001", "code": "x"}}
    )
    with pytest.raises(ExternalServiceError) as raised:
        generate_answer("q", evidence, settings)
    assert raised.value.kind == kind
    assert "sk-test-FAKE" not in str(raised.value) and "sk-test-FAKE" not in raised.value.detail


# --- Adaptive evidence assessment (Phase 4) ---


def test_assessment_request_uses_strict_structured_output_and_its_own_token_budget(
    server: FakeOpenAIServer, settings_factory: SettingsFactory, evidence: list[RetrievedChunk]
) -> None:
    from adaptive_corpus import build_catalog
    from helpers import make_assessment

    from atlasflow.rag.assessment import assess_evidence

    settings = settings_factory(
        **RAG_SETTINGS, api_max_retries=0, answer_max_output_tokens=777, assessment_max_output_tokens=555
    )
    expected = make_assessment(
        temporal_intent="current",
        evidence_status="partial",
        relevant_chunk_ids=["doc-01:c000"],
        needs_retry=True,
        rewritten_query="Enterprise audit retention",
    )
    server.chat_reply = server.completion(expected.model_dump_json())
    result = assess_evidence(
        "How long are logs kept?", evidence, build_catalog(), settings, retry_available=True
    )
    (path, body) = server.requests[0]
    assert path.endswith("/chat/completions")
    assert body["max_completion_tokens"] == 555  # the assessment budget, not the answer budget (777)
    assert "temperature" not in body and "max_tokens" not in body
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["name"] == "EvidenceAssessment"
    assert set(schema["schema"]["required"]) == set(schema["schema"]["properties"])
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "evidence assessment component" in body["messages"][0]["content"]
    assert "How long are logs kept?" in body["messages"][1]["content"]
    assert result.assessment.needs_retry and result.assessment.rewritten_query == "Enterprise audit retention"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (120, 40)


def test_a_retry_request_without_a_query_is_rejected_by_the_real_parser(
    server: FakeOpenAIServer, settings_factory: SettingsFactory, evidence: list[RetrievedChunk]
) -> None:
    from adaptive_corpus import build_catalog
    from helpers import make_assessment

    from atlasflow.rag.assessment import assess_evidence

    settings = settings_factory(**RAG_SETTINGS, api_max_retries=0)
    bad = make_assessment().model_dump(mode="json") | {"needs_retry": True, "rewritten_query": None}
    server.chat_reply = server.completion(json.dumps(bad))
    with pytest.raises(GenerationError) as raised:
        assess_evidence("q", evidence, build_catalog(), settings, retry_available=True)
    assert raised.value.kind == "malformed_output"


def test_a_real_chat_model_call_is_traced_with_rendered_io_and_usage_but_no_credentials(
    server: FakeOpenAIServer,
    settings_factory: SettingsFactory,
    evidence: list[RetrievedChunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real ChatOpenAI + LangChain tracer under our root run (recording client, no network)."""
    from fakes import RecordingLangSmithClient
    from helpers import FAKE_OPENAI_KEY, FAKE_PINECONE_KEY

    from atlasflow import tracing

    traced = settings_factory(
        **RAG_SETTINGS, api_max_retries=0, langsmith_tracing=True, langsmith_api_key="ls-test-FAKE-0123456789"
    )
    recording = RecordingLangSmithClient.create()
    monkeypatch.setattr(tracing, "get_client", lambda settings: recording)
    with tracing.request_trace(traced, inputs={"question": "q"}, metadata={}) as handle:
        generate_answer("How long are logs kept?", evidence, traced)
        root_id = handle.run_id
    runs = [run for run in recording.created if run["name"] != tracing.ROOT_RUN_NAME]
    chain = next(run for run in runs if run["name"] == "grounded_generation")
    assert str(chain["parent_run_id"]) == root_id  # nested under the application's root run
    payload = json.dumps([recording.created, recording.updated], default=str)
    assert "How long are logs kept?" in payload and "Logs are kept 365 days." in payload  # rendered input is inspectable
    assert "Audit logs are kept for 365 days." in payload  # ...and so is the structured output
    assert '"total_tokens": 160' in payload or "'total_tokens': 160" in payload  # actual provider-reported usage
    assert FAKE_OPENAI_KEY not in payload and FAKE_PINECONE_KEY not in payload  # credentials are never traced
    assert "Bearer" not in payload
