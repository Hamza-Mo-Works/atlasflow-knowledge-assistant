"""Shared offline test fixtures (no network, no real .env)."""

import socket
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from helpers import ALPHA_MD, BETA_MD, make_manifest, make_meta

from atlasflow import chunk_store, clients, errors, tracing
from atlasflow.retrieval import bm25, evidence
from atlasflow.config import Settings, get_settings
from atlasflow.schemas import AuthorityInfo, DocumentDate, Manifest, RelatedDocument

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Guarantee tests never read the owner's real .env, keys or process settings."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
    get_settings.cache_clear()
    clients.reset_default_clients()
    chunk_store._cache.clear()
    bm25._cache.clear()
    evidence._catalog_cache.clear()
    monkeypatch.setattr(errors, "_sleep", lambda seconds: None)  # no real retry backoff
    yield
    get_settings.cache_clear()
    clients.reset_default_clients()


def _install_process_wide_network_guard() -> None:
    """Block non-loopback connections for the whole test process, not just while a test runs.

    The per-test fixture below only lasts as long as one test. A background thread started by a test
    (for example a LangSmith batch worker) can outlive it, so this guard is installed once at import
    and the per-test fixture restores to it, never to the real ``connect``.
    """
    if getattr(socket.socket.connect, "_atlasflow_guard", False):
        return
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address: object) -> object:
        host = address[0] if isinstance(address, tuple) else address
        if host not in _LOOPBACK:
            raise RuntimeError(f"network access is blocked in tests (tried {host!r})")
        return real_connect(self, address)

    guarded_connect._atlasflow_guard = True  # type: ignore[attr-defined]
    socket.socket.connect = guarded_connect  # type: ignore[method-assign]


_install_process_wide_network_guard()


@pytest.fixture(autouse=True)
def forbid_real_langsmith_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that enables tracing must inject a recording client; a real one would start batch threads."""

    def refuse(settings: object) -> None:
        raise AssertionError("tests must inject a recording LangSmith client (see fakes.RecordingLangSmithClient)")

    monkeypatch.setattr(tracing, "get_client", refuse)
    tracing.reset_clients()


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to reach a non-loopback address."""
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address: object) -> object:
        host = address[0] if isinstance(address, tuple) else address
        if host not in _LOOPBACK:
            raise RuntimeError(f"network access is blocked in tests (tried {host!r})")
        return real_connect(self, address)

    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        if host not in _LOOPBACK:
            raise RuntimeError(f"DNS resolution is blocked in tests (tried {host!r})")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


@pytest.fixture
def tiny_kb(tmp_path: Path) -> Path:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "alpha-guide.md").write_text(ALPHA_MD, encoding="utf-8")
    (kb / "beta-policy.md").write_text(BETA_MD, encoding="utf-8")
    return kb


@pytest.fixture
def tiny_manifest() -> Manifest:
    return make_manifest(
        [
            make_meta(
                date=DocumentDate(
                    value="2026-01-01", kind="last_updated", evidence="Last updated: 2026-01-01"
                ),
                related=[
                    RelatedDocument(doc_id="beta-policy", relation="see_also", basis="inferred")
                ],
            ),
            make_meta(
                "beta-policy",
                "Beta Policy",
                authority=AuthorityInfo(
                    level="authoritative",
                    basis="explicit",
                    evidence="This page is the authoritative source for beta rules.",
                    authoritative_for=["beta rules"],
                ),
            ),
        ]
    )


@pytest.fixture
def settings_factory(tmp_path: Path) -> Callable[..., Settings]:
    def factory(**overrides: object) -> Settings:
        values: dict[str, object] = {
            "artifacts_dir": tmp_path / "artifacts",
            "tokenizer": "approx",
        }
        values.update(overrides)
        return Settings(_env_file=None, **values)  # type: ignore[arg-type]

    return factory
