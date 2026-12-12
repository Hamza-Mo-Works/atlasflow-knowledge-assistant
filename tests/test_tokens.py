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


def _fail_if_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    def no_network(*_: object, **__: object) -> None:
        raise AssertionError("must not attempt to load/download an encoding")

    monkeypatch.setattr(tiktoken, "get_encoding", no_network)


def test_missing_vocabulary_raises_actionable_error_without_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))  # empty cache
    _fail_if_loaded(monkeypatch)
    with pytest.raises(TokenizerUnavailableError) as exc:
        get_tokenizer("tiktoken", "cl100k_base")
    message = str(exc.value)
    assert "not in the local cache" in message
    assert "tiktoken.get_encoding('cl100k_base')" in message
    assert "TOKENIZER=approx" in message
    assert "TIKTOKEN_CACHE_DIR" in message


@pytest.mark.parametrize("content", [b"", b"truncated vocabulary", b"x" * 2048])
def test_corrupt_vocabulary_raises_actionable_error_without_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes
) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    _fail_if_loaded(monkeypatch)
    (tokens._vocab_cache_path("cl100k_base")).write_bytes(content)
    with pytest.raises(TokenizerUnavailableError) as exc:
        get_tokenizer("tiktoken", "cl100k_base")
    message = str(exc.value)
    assert "incomplete or corrupt" in message
    assert "Delete" in message and "tiktoken.get_encoding('cl100k_base')" in message
    assert (tmp_path / hashlib.sha1(tokens._TIKTOKEN_VOCABS["cl100k_base"][0].encode()).hexdigest()).exists()


def test_unsupported_encoding_raises_clear_error() -> None:
    for encoding in ("not_an_encoding", "o200k_base"):
        with pytest.raises(TokenizerUnavailableError, match="Unsupported TOKENIZER_ENCODING"):
            get_tokenizer("tiktoken", encoding)


def test_intact_cached_vocabulary_is_loaded_through_tiktoken(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tiktoken

    class FakeEncoding:
        def encode(self, text: str) -> list[int]:
            return list(range(len(text.split())))

    requested: list[str] = []

    def fake_get_encoding(name: str) -> FakeEncoding:
        requested.append(name)
        return FakeEncoding()

    fake_vocab = b"fake vocabulary"
    url = tokens._TIKTOKEN_VOCABS["cl100k_base"][0]
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(
        tokens._TIKTOKEN_VOCABS, "cl100k_base", (url, hashlib.sha256(fake_vocab).hexdigest())
    )
    tokens._vocab_cache_path("cl100k_base").write_bytes(fake_vocab)
    monkeypatch.setattr(tiktoken, "get_encoding", fake_get_encoding)

    tokenizer = get_tokenizer("tiktoken", "cl100k_base")
    assert requested == ["cl100k_base"]
    assert tokenizer.exact is True
    assert tokenizer.name == "tiktoken:cl100k_base"
    assert tokenizer.count("three whole words") == 3
    assert tokens.vocab_cache_ok("cl100k_base") is True


def test_loader_errors_are_wrapped_with_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tiktoken

    fake_vocab = b"fake vocabulary"
    url = tokens._TIKTOKEN_VOCABS["cl100k_base"][0]
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(
        tokens._TIKTOKEN_VOCABS, "cl100k_base", (url, hashlib.sha256(fake_vocab).hexdigest())
    )
    tokens._vocab_cache_path("cl100k_base").write_bytes(fake_vocab)

    def broken(_: str) -> None:
        raise ValueError("bad vocab")

    monkeypatch.setattr(tiktoken, "get_encoding", broken)
    with pytest.raises(TokenizerUnavailableError, match="could not load"):
        get_tokenizer("tiktoken", "cl100k_base")


def test_cache_dir_resolution_prefers_explicit_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(tmp_path / "gym"))
    assert tokens.tiktoken_cache_dir() == tmp_path / "gym"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tik"))
    assert tokens.tiktoken_cache_dir() == tmp_path / "tik"
    assert tokens.vocab_cache_ok("cl100k_base") is False  # empty directory


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError):
        get_tokenizer("magic")


def test_real_cl100k_counts_when_vocabulary_is_already_cached() -> None:
    """Uses the owner-initialized local cache only; skipped when absent (no download)."""
    if not tokens.vocab_cache_ok("cl100k_base"):
        pytest.skip("cl100k_base vocabulary is not cached (or is corrupt) locally")
    tokenizer = get_tokenizer("tiktoken", "cl100k_base")
    assert tokenizer.exact is True
    assert tokenizer.count("hello world") == 2
    assert tokenizer.count("") == 0
