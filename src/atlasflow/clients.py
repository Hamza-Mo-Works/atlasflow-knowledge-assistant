"""Lazy factories for the external service clients (OpenAI via LangChain, Pinecone).

- Importing this module creates nothing and makes no network call; a client is
  built on first use and then reused for the same ``Settings`` object.
- Credentials come from ``Settings`` and are validated when a client is built
  (``ConfigError`` names the missing setting, never a value).
- Timeouts and bounded retries come from ``REQUEST_TIMEOUT_S`` / ``API_MAX_RETRIES``.
- Keys are passed as ``SecretStr`` and are never logged.
- Omitting ``settings`` uses the process-wide ``get_settings()``.
"""

from collections.abc import Callable
from typing import Any, TypeVar

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pinecone import Pinecone

from atlasflow.config import EMBEDDING_MODEL_LIMITS, Settings, get_settings
from atlasflow.errors import call_with_retries

T = TypeVar("T")

# Keyed by (client name, id(settings)). The entry keeps a strong reference to the
# settings object so its id cannot be reused by a different object.
_cache: dict[tuple[str, int], tuple[Settings, Any]] = {}


def _get_or_build(name: str, settings: Settings | None, build: Callable[[Settings], T]) -> T:
    settings = settings if settings is not None else get_settings()
    key = (name, id(settings))
    if key not in _cache:
        _cache[key] = (settings, build(settings))
    return _cache[key][1]


def reset_default_clients() -> None:
    """Drop all cached clients (used by tests)."""
    _cache.clear()


def _build_embeddings(settings: Settings) -> OpenAIEmbeddings:
    settings.require_openai_key()
    assert settings.openai_api_key is not None
    # Fixed-dimension models (ada-002) reject the ``dimensions`` parameter.
    dimensions_fixed = EMBEDDING_MODEL_LIMITS[settings.embedding_model][1]
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=None if dimensions_fixed else settings.embedding_dimensions,
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout_s,
        max_retries=settings.api_max_retries,
        # Send raw text. Chunks and queries are far below the model's context limit,
        # and this avoids client-side tokenization (and any tokenizer download).
        check_embedding_ctx_length=False,
    )


def _build_chat_model(settings: Settings) -> ChatOpenAI:
    settings.require_openai_key()
    assert settings.openai_api_key is not None
    # Only parameters every supported chat model accepts are sent. Notably no
    # ``temperature``: reasoning-style models reject non-default values.
    return ChatOpenAI(
        model=settings.require_chat_model(),
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout_s,
        max_retries=settings.api_max_retries,
        max_tokens=settings.answer_max_output_tokens,
    )


def _build_pinecone_client(settings: Settings) -> Pinecone:
    api_key, _ = settings.require_pinecone_settings()
    return Pinecone(api_key=api_key)


def _build_pinecone_index(settings: Settings) -> Any:
    _, index_name = settings.require_pinecone_settings()
    client = get_pinecone_client(settings)
    # Resolves the index host through the control plane (a network call) on first use.
    return call_with_retries(
        "Pinecone",
        "resolve index",
        lambda: client.Index(name=index_name),
        max_retries=settings.api_max_retries,
    )


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    """OpenAI embeddings client (configured model and dimensions)."""
    return _get_or_build("embeddings", settings, _build_embeddings)


def get_chat_model(settings: Settings | None = None) -> ChatOpenAI:
    """ChatOpenAI client for grounded generation (``CHAT_MODEL``)."""
    return _get_or_build("chat_model", settings, _build_chat_model)


def get_pinecone_client(settings: Settings | None = None) -> Pinecone:
    """Pinecone control-plane client. Requires ``PINECONE_API_KEY`` and ``PINECONE_INDEX_NAME``."""
    return _get_or_build("pinecone", settings, _build_pinecone_client)


def get_pinecone_index(settings: Settings | None = None) -> Any:
    """Data-plane handle for the configured index."""
    return _get_or_build("pinecone_index", settings, _build_pinecone_index)
