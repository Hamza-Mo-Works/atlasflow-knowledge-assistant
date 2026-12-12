"""Offline tests for external-service error classification and bounded retries."""

import logging

import openai
import pytest
import urllib3.exceptions
from langchain_openai._compat import httpx as sdk_httpx
from pinecone.exceptions import (
    NotFoundException,
    PineconeApiException,
    PineconeProtocolError,
    ServiceException,
    UnauthorizedException,
)

from atlasflow import errors
from atlasflow.errors import ExternalServiceError, call_with_retries, classify_exception

SECRET = "sk-proj-SECRET-VALUE-9999"
REQUEST = sdk_httpx.Request("POST", "https://api.openai.com/v1/test")


def openai_status_error(cls: type[openai.APIStatusError], status: int, code: str | None = None):
    response = sdk_httpx.Response(status, request=REQUEST)
    return cls(f"Incorrect API key provided: {SECRET}", response=response, body={"code": code})


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (openai_status_error(openai.AuthenticationError, 401), "authentication"),
        (openai_status_error(openai.PermissionDeniedError, 403), "authentication"),
        (openai_status_error(openai.RateLimitError, 429, "insufficient_quota"), "rate_limit"),
        (openai_status_error(openai.BadRequestError, 400), "bad_request"),
        (openai_status_error(openai.NotFoundError, 404), "not_found"),
        (openai_status_error(openai.InternalServerError, 500), "service"),
        (openai.APITimeoutError(request=REQUEST), "timeout"),
        (openai.APIConnectionError(request=REQUEST), "connection"),
        (PineconeApiException(status=429, reason="Too Many Requests"), "rate_limit"),
        (UnauthorizedException(status=401, reason="Unauthorized"), "authentication"),
        (NotFoundException(status=404, reason="Not Found"), "not_found"),
        (ServiceException(status=503, reason="Unavailable"), "service"),
        (PineconeApiException(status=400, reason="Bad Request"), "bad_request"),
        (PineconeProtocolError("Connection failed"), "connection"),
        (urllib3.exceptions.ReadTimeoutError(None, "https://x", "read timed out"), "timeout"),
        (urllib3.exceptions.ProtocolError("reset"), "connection"),
        (TimeoutError(), "timeout"),
        (ConnectionError(), "connection"),
        (ValueError("unexpected"), "unknown"),
    ],
)
def test_exceptions_are_classified(exc: Exception, kind: str) -> None:
    assert classify_exception("Service", "op", exc).kind == kind


def test_classified_errors_never_contain_provider_message_or_secrets() -> None:
    exc = openai_status_error(openai.AuthenticationError, 401, "invalid_api_key")
    assert SECRET in str(exc)  # the raw provider error does echo (part of) the key
    error = classify_exception("OpenAI", "embed query", exc)
    assert SECRET not in str(error)
    assert SECRET not in error.detail
    assert error.detail == "AuthenticationError status=401 code=invalid_api_key"


def test_describe_exception_ignores_unsafe_codes() -> None:
    exc = openai_status_error(openai.BadRequestError, 400, "bad code with spaces and \n newline")
    assert errors.describe_exception(exc) == "BadRequestError status=400"


def test_already_classified_error_passes_through() -> None:
    original = ExternalServiceError("Pinecone", "query", "timeout")
    assert classify_exception("Other", "x", original) is original


def test_transient_failures_are_retried_then_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr(errors, "_sleep", delays.append)
    attempts = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise ServiceException(status=503, reason="Unavailable")
        return "ok"

    assert call_with_retries("Pinecone", "op", flaky, max_retries=2) == "ok"
    assert len(attempts) == 3
    assert delays == [1.0, 2.0]  # bounded exponential backoff


def test_retries_are_bounded_then_raise_classified_error() -> None:
    attempts = []

    def always_rate_limited() -> None:
        attempts.append(1)
        raise PineconeApiException(status=429, reason="Too Many Requests")

    with pytest.raises(ExternalServiceError) as raised:
        call_with_retries("Pinecone", "op", always_rate_limited, max_retries=2)
    assert len(attempts) == 3  # first try + 2 retries
    assert raised.value.kind == "rate_limit"
    assert isinstance(raised.value.__cause__, PineconeApiException)


@pytest.mark.parametrize("exc", [UnauthorizedException(status=401), NotFoundException(status=404), ValueError("x")])
def test_non_transient_failures_are_not_retried(exc: Exception) -> None:
    attempts = []

    def failing() -> None:
        attempts.append(1)
        raise exc

    with pytest.raises(ExternalServiceError):
        call_with_retries("Pinecone", "op", failing, max_retries=3)
    assert len(attempts) == 1


def test_zero_retries_means_single_attempt() -> None:
    attempts = []

    def failing() -> None:
        attempts.append(1)
        raise ServiceException(status=500)

    with pytest.raises(ExternalServiceError):
        call_with_retries("Pinecone", "op", failing, max_retries=0)
    assert len(attempts) == 1


def test_retry_logging_omits_provider_messages(caplog: pytest.LogCaptureFixture) -> None:
    def failing() -> None:
        raise openai_status_error(openai.RateLimitError, 429, "rate_limit_exceeded")

    with caplog.at_level(logging.DEBUG, logger="atlasflow"), pytest.raises(ExternalServiceError):
        call_with_retries("OpenAI", "op", failing, max_retries=1)
    assert SECRET not in caplog.text
    assert "RateLimitError" in caplog.text
