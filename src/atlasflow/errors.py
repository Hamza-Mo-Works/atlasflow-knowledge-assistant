"""Safe error types and classification of external-service failures.

Messages produced here never contain request headers, API keys or raw provider
error bodies: provider error text can echo (partially masked) credentials, so
only the exception class, HTTP status and a short error code are ever logged.
"""

import logging
import re
import time
from collections.abc import Callable
from typing import Literal, TypeVar

import openai
import urllib3.exceptions
from pinecone.exceptions import PineconeApiException, PineconeProtocolError

logger = logging.getLogger(__name__)

T = TypeVar("T")

ErrorKind = Literal[
    "authentication",
    "rate_limit",
    "connection",
    "timeout",
    "bad_request",
    "not_found",
    "service",
    "unknown",
]
# Transient failures worth a bounded retry. Authentication and bad requests are not.
RETRYABLE_KINDS: frozenset[str] = frozenset({"rate_limit", "connection", "timeout", "service"})

_KIND_MESSAGES: dict[str, str] = {
    "authentication": "{service} rejected the configured credentials.",
    "rate_limit": "{service} rate limit or quota reached; try again later.",
    "connection": "Could not reach {service}.",
    "timeout": "{service} did not respond in time.",
    "bad_request": "{service} rejected the request (check model, index and parameter settings).",
    "not_found": "{service} resource not found (check the configured model or index name).",
    "service": "{service} reported a temporary service error.",
    "unknown": "Unexpected error while calling {service}.",
}
_SAFE_CODE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_BASE_RETRY_DELAY_S = 1.0


class AtlasFlowError(RuntimeError):
    """Base class for application errors that are safe to show to an operator."""


class ExternalServiceError(AtlasFlowError):
    """A classified, safe-to-display failure of an external service call."""

    def __init__(self, service: str, operation: str, kind: ErrorKind, detail: str = "") -> None:
        self.service = service
        self.operation = operation
        self.kind: ErrorKind = kind
        self.detail = detail  # exception class / status / code only; never a raw message
        super().__init__(f"{_KIND_MESSAGES[kind].format(service=service)} ({operation})")

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS


class KnowledgeBaseDataError(AtlasFlowError):
    """Local canonical chunk data is missing, corrupt or inconsistent."""


class IndexMismatchError(AtlasFlowError):
    """The vector index is incompatible with, or out of date relative to, the local corpus."""


class EmbeddingError(AtlasFlowError):
    """The embedding service returned a malformed response (wrong count or dimensions)."""


def describe_exception(exc: BaseException) -> str:
    """Return a log-safe description: class name, HTTP status and short error code only."""
    parts = [type(exc).__name__]
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int):
        parts.append(f"status={status}")
    code = getattr(exc, "code", None)
    if isinstance(code, str) and _SAFE_CODE.match(code):
        parts.append(f"code={code}")
    return " ".join(parts)


def _kind_from_status(status: int | None) -> ErrorKind:
    if status in (401, 403):
        return "authentication"
    if status == 404:
        return "not_found"
    if status == 429:
        return "rate_limit"
    if status is not None and status >= 500:
        return "service"
    if status is not None and 400 <= status < 500:
        return "bad_request"
    return "unknown"


def classify_exception(service: str, operation: str, exc: BaseException) -> ExternalServiceError:
    """Map an OpenAI, Pinecone or network exception to an ``ExternalServiceError``."""
    if isinstance(exc, ExternalServiceError):
        return exc
    kind: ErrorKind
    # Order matters: APITimeoutError is a subclass of APIConnectionError.
    if isinstance(exc, openai.APITimeoutError):
        kind = "timeout"
    elif isinstance(exc, openai.APIConnectionError):
        kind = "connection"
    elif isinstance(exc, openai.APIStatusError):
        kind = _kind_from_status(exc.status_code)
    elif isinstance(exc, PineconeApiException):
        kind = _kind_from_status(exc.status if isinstance(exc.status, int) else None)
    elif isinstance(exc, urllib3.exceptions.TimeoutError | TimeoutError):
        kind = "timeout"
    elif isinstance(exc, PineconeProtocolError | urllib3.exceptions.HTTPError | OSError):
        kind = "connection"
    else:
        kind = "unknown"
    return ExternalServiceError(service, operation, kind, describe_exception(exc))


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def call_with_retries(
    service: str,
    operation: str,
    func: Callable[[], T],
    *,
    max_retries: int,
) -> T:
    """Call ``func``, retrying transient failures with bounded exponential backoff.

    Raises ``ExternalServiceError`` once retries are exhausted or the failure is not
    transient. The original exception is chained for debugging but never logged verbatim.
    """
    attempt = 0
    while True:
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - classified and re-raised below
            error = classify_exception(service, operation, exc)
            if not error.retryable or attempt >= max_retries:
                logger.error("%s %s failed: %s (%s)", service, operation, error.kind, error.detail)
                raise error from exc
            delay = _BASE_RETRY_DELAY_S * (2**attempt)
            attempt += 1
            logger.warning(
                "%s %s failed (%s, %s); retry %d/%d in %.1fs",
                service,
                operation,
                error.kind,
                error.detail,
                attempt,
                max_retries,
                delay,
            )
            _sleep(delay)
