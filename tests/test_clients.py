"""Offline tests for the lazy external-client factories (no network is ever attempted)."""

from collections.abc import Callable

import pytest
from openai.lib._parsing import type_to_response_format_param
from pinecone.exceptions import UnauthorizedException

from atlasflow import clients
from atlasflow.config import ConfigError, Settings
from atlasflow.errors import ExternalServiceError
from atlasflow.schemas import LLMAnswer
from helpers import FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, RAG_SETTINGS

SettingsFactory = Callable[..., Settings]


@pytest.fixture
def settings(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS)


def test_embeddings_client_configuration(settings_factory: SettingsFactory) -> None:
    s = settings_factory(**RAG_SETTINGS, request_timeout_s=12.5, api_max_retries=3)
    embeddings = clients.get_embeddings(s)
    assert embeddings.model == "text-embedding-3-small"
    assert embeddings.dimensions == 64
    assert embeddings.request_timeout == 12.5
    assert embeddings.max_retries == 3
    # Raw text is sent, so no client-side tokenizer (and no tokenizer download) is involved.
    assert embeddings.check_embedding_ctx_length is False


def test_fixed_dimension_embedding_model_does_not_send_dimensions(settings_factory: SettingsFactory) -> None:
    s = settings_factory(
        **{**RAG_SETTINGS, "embedding_model": "text-embedding-ada-002", "embedding_dimensions": 1536}
    )
    assert clients.get_embeddings(s).dimensions is None


def test_chat_model_configuration_sends_only_universally_supported_parameters(
    settings_factory: SettingsFactory,
) -> None:
    s = settings_factory(**RAG_SETTINGS, request_timeout_s=20, api_max_retries=1, answer_max_output_tokens=1234)
    model = clients.get_chat_model(s)
    assert model.model_name == "test-chat-model"
    assert (model.request_timeout, model.max_retries) == (20, 1)
    assert model.temperature is None  # reasoning models reject non-default temperatures
    payload = model._get_request_payload([("human", "hi")])
    assert payload["max_completion_tokens"] == 1234
    assert "temperature" not in payload and "max_tokens" not in payload


def test_structured_output_schema_is_strict_compatible_with_installed_sdk(settings: Settings) -> None:
    model = clients.get_chat_model(settings)
    # Building the runnable must work offline with the installed LangChain/OpenAI SDK.
    model.with_structured_output(LLMAnswer, method="json_schema", strict=True, include_raw=True)
    response_format = type_to_response_format_param(LLMAnswer)["json_schema"]
    assert response_format["strict"] is True

    def check(node: dict) -> None:
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])  # strict mode: all required
        for child in [*node.get("properties", {}).values(), *node.get("$defs", {}).values()]:
            check(child)

    check(response_format["schema"])


def test_clients_are_reused_per_settings_and_resettable(
    settings: Settings, settings_factory: SettingsFactory
) -> None:
    first = clients.get_embeddings(settings)
    assert clients.get_embeddings(settings) is first
    assert clients.get_embeddings(settings_factory(**RAG_SETTINGS)) is not first
    clients.reset_default_clients()
    assert clients.get_embeddings(settings) is not first


def test_default_settings_come_from_get_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "OPENAI_API_KEY": FAKE_OPENAI_KEY,
        "CHAT_MODEL": "env-model",
        "EMBEDDING_DIMENSIONS": "32",
    }.items():
        monkeypatch.setenv(name, value)
    assert clients.get_chat_model().model_name == "env-model"
    assert clients.get_embeddings().dimensions == 32


def test_missing_credentials_raise_config_error_naming_the_setting(settings_factory: SettingsFactory) -> None:
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        clients.get_embeddings(settings_factory())
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        clients.get_chat_model(settings_factory())
    with pytest.raises(ConfigError, match="CHAT_MODEL"):
        clients.get_chat_model(settings_factory(openai_api_key=FAKE_OPENAI_KEY))
    with pytest.raises(ConfigError, match="PINECONE_API_KEY"):
        clients.get_pinecone_client(settings_factory())


def test_secrets_never_appear_in_client_representations(settings: Settings) -> None:
    for client in (clients.get_embeddings(settings), clients.get_chat_model(settings)):
        assert FAKE_OPENAI_KEY not in repr(client)
        assert FAKE_OPENAI_KEY not in str(client)
    assert FAKE_PINECONE_KEY not in repr(clients.get_pinecone_client(settings))


def test_pinecone_index_resolved_by_configured_name(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved: list[str] = []

    class FakePineconeClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == FAKE_PINECONE_KEY

        def Index(self, name: str = "", host: str = "") -> str:  # noqa: N802 - SDK name
            resolved.append(name)
            return "index-handle"

    monkeypatch.setattr(clients, "Pinecone", FakePineconeClient)
    assert clients.get_pinecone_index(settings) == "index-handle"
    assert clients.get_pinecone_index(settings) == "index-handle"
    assert resolved == ["test-index"]  # resolved once, then cached


def test_pinecone_index_failures_are_classified(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RejectingClient:
        def __init__(self, api_key: str) -> None: ...

        def Index(self, name: str = "", host: str = "") -> None:  # noqa: N802 - SDK name
            raise UnauthorizedException(status=401, reason="Unauthorized")

    monkeypatch.setattr(clients, "Pinecone", RejectingClient)
    with pytest.raises(ExternalServiceError) as raised:
        clients.get_pinecone_index(settings)
    assert raised.value.kind == "authentication"
