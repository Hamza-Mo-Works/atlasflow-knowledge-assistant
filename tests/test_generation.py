"""Offline tests for structured generation, using a fake chat model."""

from collections.abc import Callable

import openai
import pytest
from fakes import FakeChatModel, structured_response
from helpers import RAG_SETTINGS, make_chunk
from langchain_core.exceptions import ModelRefusalError, OutputParserException
from langchain_openai._compat import httpx as sdk_httpx
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from pydantic import ValidationError

from atlasflow.config import ConfigError, Settings
from atlasflow.errors import ExternalServiceError
from atlasflow.rag.generation import GenerationError, generate_answer
from atlasflow.rag.prompts import SYSTEM_PROMPT
from atlasflow.schemas import LLMAnswer, LLMClaim, RetrievedChunk

SettingsFactory = Callable[..., Settings]


@pytest.fixture
def settings(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS)


@pytest.fixture
def evidence() -> list[RetrievedChunk]:
    return [RetrievedChunk(rank=1, score=0.8, chunk=make_chunk(1, 0, text="Logs are kept 365 days."))]


def good_answer() -> LLMAnswer:
    return LLMAnswer(
        status="answered",
        answer="Audit logs are kept for 365 days.",
        claims=[LLMClaim(text="Logs are kept 365 days.", chunk_ids=["doc-01:c000"])],
        limitations=[],
        conflict_resolved=False,
    )


def generate(model: FakeChatModel, settings: Settings, evidence: list[RetrievedChunk]):
    return generate_answer("How long are logs kept?", evidence, settings, chat_model=model)


def test_structured_output_is_requested_natively_with_strict_schema(settings: Settings, evidence) -> None:
    model = FakeChatModel(structured_response(good_answer()))
    generate(model, settings, evidence)
    ((schema, kwargs),) = model.structured_output_calls
    assert schema is LLMAnswer
    assert kwargs == {"method": "json_schema", "strict": True, "include_raw": True}


def test_exactly_one_model_call_with_system_and_user_messages(settings: Settings, evidence) -> None:
    model = FakeChatModel(structured_response(good_answer()))
    generate(model, settings, evidence)
    (messages,) = model.invocations
    assert [m.type for m in messages] == ["system", "human"]
    assert messages[0].content == SYSTEM_PROMPT
    assert "doc-01:c000" in messages[1].content and "How long are logs kept?" in messages[1].content


def test_successful_result_carries_answer_and_token_usage(settings: Settings, evidence) -> None:
    result = generate(FakeChatModel(structured_response(good_answer(), usage=(300, 50))), settings, evidence)
    assert result.answer.status == "answered" and result.answer.claims[0].chunk_ids == ["doc-01:c000"]
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens) == (300, 50, 350)


def test_missing_usage_metadata_is_tolerated(settings: Settings, evidence) -> None:
    response = structured_response(good_answer())
    response["raw"].usage_metadata = None
    assert generate(FakeChatModel(response), settings, evidence).usage is None


def test_dict_parsed_output_is_validated(settings: Settings, evidence) -> None:
    response = structured_response(None)
    response["parsed"] = good_answer().model_dump()
    assert generate(FakeChatModel(response), settings, evidence).answer.answer.startswith("Audit logs")
    response["parsed"] = {"status": "bogus"}
    with pytest.raises(GenerationError) as raised:
        generate(FakeChatModel(response), settings, evidence)
    assert raised.value.kind == "malformed_output"


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (structured_response(None, parsing_error=ModelRefusalError("no")), "refusal"),
        (structured_response(None, refusal="I can't help with that"), "refusal"),
        (structured_response(None, parsing_error=ValueError("bad json")), "malformed_output"),
        (structured_response(None, parsing_error=ValueError("cut"), finish_reason="length"), "truncated"),
        (structured_response(None, finish_reason="length"), "truncated"),
        (structured_response(None), "empty_output"),
        ("not a dict", "malformed_output"),
    ],
)
def test_unusable_model_output_fails_safely(settings: Settings, evidence, response, kind: str) -> None:
    with pytest.raises(GenerationError) as raised:
        generate(FakeChatModel(response), settings, evidence)
    assert raised.value.kind == kind


def test_blank_answer_text_is_an_empty_output_failure(settings: Settings, evidence) -> None:
    blank = good_answer().model_copy(update={"answer": "   "})
    with pytest.raises(GenerationError) as raised:
        generate(FakeChatModel(structured_response(blank)), settings, evidence)
    assert raised.value.kind == "empty_output"


def _length_error() -> Exception:
    completion = ChatCompletion(
        id="x",
        object="chat.completion",
        created=1,
        model="m",
        choices=[Choice(index=0, finish_reason="length", message=ChatCompletionMessage(role="assistant", content="{"))],
    )
    return openai.LengthFinishReasonError(completion=completion)


def _validation_error() -> Exception:
    try:
        LLMAnswer.model_validate({"status": "nope"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a validation error")


@pytest.mark.parametrize(
    ("raised_exception", "kind"),
    [
        (ModelRefusalError("declined"), "refusal"),
        (openai.ContentFilterFinishReasonError(), "refusal"),
        (_length_error(), "truncated"),
        (_validation_error(), "malformed_output"),
        (OutputParserException("bad json"), "malformed_output"),
    ],
)
def test_failures_raised_by_the_sdk_are_mapped_to_generation_errors(
    settings: Settings, evidence, raised_exception: Exception, kind: str
) -> None:
    with pytest.raises(GenerationError) as raised:
        generate(FakeChatModel(raised_exception), settings, evidence)
    assert raised.value.kind == kind


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (openai.AuthenticationError("bad key", response=sdk_httpx.Response(401, request=sdk_httpx.Request("POST", "https://x")), body=None), "authentication"),
        (openai.RateLimitError("slow down", response=sdk_httpx.Response(429, request=sdk_httpx.Request("POST", "https://x")), body=None), "rate_limit"),
        (openai.APITimeoutError(request=sdk_httpx.Request("POST", "https://x")), "timeout"),
        (openai.APIConnectionError(request=sdk_httpx.Request("POST", "https://x")), "connection"),
        (RuntimeError("anything else"), "unknown"),
    ],
)
def test_service_errors_are_classified_without_inventing_an_answer(
    settings: Settings, evidence, exc: Exception, kind: str
) -> None:
    with pytest.raises(ExternalServiceError) as raised:
        generate(FakeChatModel(exc), settings, evidence)
    assert raised.value.kind == kind and raised.value.service == "OpenAI"


def test_generation_without_evidence_is_a_programming_error(settings: Settings) -> None:
    model = FakeChatModel(structured_response(good_answer()))
    with pytest.raises(ValueError):
        generate_answer("q", [], settings, chat_model=model)
    assert model.invocations == []


def test_missing_chat_configuration_names_the_setting(settings_factory: SettingsFactory, evidence) -> None:
    with pytest.raises(ConfigError, match="CHAT_MODEL"):
        generate_answer("q", evidence, settings_factory(openai_api_key="sk-test-x"))


def test_llm_schema_rejects_extra_and_invalid_fields() -> None:
    base = good_answer().model_dump()
    with pytest.raises(ValidationError):
        LLMAnswer.model_validate({**base, "extra": 1})
    with pytest.raises(ValidationError):
        LLMAnswer.model_validate({**base, "status": "maybe"})
