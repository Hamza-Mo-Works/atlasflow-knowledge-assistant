"""Offline tests for token counting backends (never downloads a vocabulary)."""

import hashlib
from pathlib import Path

import pytest

from atlasflow.ingestion import tokens
from atlasflow.ingestion.tokens import (
    TokenizerUnavailableError,
    approx_token_count,
    get_tokenizer,
)


def test_approx_is_an_estimate_flagged_as_inexact() -> None:
    assert approx_token_count("") == 0
    assert approx_token_count("a" * 35) == 10
    assert approx_token_count("a" * 36) == 11
    tokenizer = get_tokenizer("approx")
    assert tokenizer.exact is False
    assert tokenizer.name.startswith("approx:")


def test_approx_backend_never_loads_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_: str) -> None:
        raise AssertionError("tiktoken must not be used")

    monkeypatch.setattr(tokens, "_tiktoken_tokenizer", boom)
    assert get_tokenizer("approx").count("abc") == 1


def test_tiktoken_is_the_default_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = tokens.Tokenizer(name="tiktoken:stub", count=len, exact=True)
    monkeypatch.setattr(tokens, "_tiktoken_tokenizer", lambda _: stub)
    assert get_tokenizer() is stub


def test_missing_vocabulary_raises_actionable_error_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tiktoken

    def no_network(*_: object, **__: object) -> None:
        raise AssertionError("must not attempt to load/download an encoding")

    monkeypatch.setattr(tokens, "_tiktoken_vocab_cached", lambda _: False)
    monkeypatch.setattr(tiktoken, "get_encoding", no_network)
    with pytest.raises(TokenizerUnavailableError) as exc:
        get_tokenizer("tiktoken", "cl100k_base")
    message = str(exc.value)
    assert "cl100k_base" in message
    assert "tiktoken.get_encoding('cl100k_base')" in message
    assert "TOKENIZER=approx" in message
    assert "TIKTOKEN_CACHE_DIR" in message


def test_unsupported_encoding_raises_clear_error() -> None:
    with pytest.raises(TokenizerUnavailableError, match="Unsupported TOKENIZER_ENCODING"):
        get_tokenizer("tiktoken", "not_an_encoding")


def test_cached_vocabulary_is_loaded_through_tiktoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tiktoken

    class FakeEncoding:
        def encode(self, text: str) -> list[int]:
            return list(range(len(text.split())))

    requested: list[str] = []

    def fake_get_encoding(name: str) -> FakeEncoding:
        requested.append(name)
        return FakeEncoding()

    monkeypatch.setattr(tokens, "_tiktoken_vocab_cached", lambda _: True)
    monkeypatch.setattr(tiktoken, "get_encoding", fake_get_encoding)
    tokenizer = get_tokenizer("tiktoken", "cl100k_base")
    assert requested == ["cl100k_base"]
    assert tokenizer.exact is True
    assert tokenizer.name == "tiktoken:cl100k_base"
    assert tokenizer.count("three whole words") == 3


def test_vocab_cache_detection_uses_local_files_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    assert tokens._tiktoken_vocab_cached("cl100k_base") is False
    url = tokens._TIKTOKEN_VOCAB_URLS["cl100k_base"]
    (tmp_path / hashlib.sha1(url.encode()).hexdigest()).write_text("x")
    assert tokens._tiktoken_vocab_cached("cl100k_base") is True
    assert tokens._tiktoken_vocab_cached("unknown_encoding") is False


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError):
        get_tokenizer("magic")


def test_real_cl100k_counts_when_vocabulary_is_already_cached() -> None:
    """Uses the owner-initialized local cache only; skipped when absent (no download)."""
    if not tokens._tiktoken_vocab_cached("cl100k_base"):
        pytest.skip("cl100k_base vocabulary is not cached locally")
    tokenizer = get_tokenizer("tiktoken", "cl100k_base")
    assert tokenizer.exact is True
    assert tokenizer.count("hello world") == 2
    assert tokenizer.count("") == 0
