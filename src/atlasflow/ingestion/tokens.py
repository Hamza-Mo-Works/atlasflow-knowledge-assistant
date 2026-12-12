"""Token counting for chunk size limits.

The default backend is ``tiktoken`` with ``cl100k_base`` (the encoding used by
``text-embedding-3-small``), which gives exact token counts.

tiktoken downloads its vocabulary on first use. To keep ingestion and tests
network-independent, this module only uses a vocabulary that is already in
tiktoken's local cache and passes its SHA-256 check. If it is missing or
corrupt, ``TokenizerUnavailableError`` is raised with instructions: there is no
implicit download and no silent fallback to estimated counts.

The ``approx`` backend is an explicitly selected, offline-only estimate for
tests. It is not a guaranteed upper bound on real token counts.
"""

import hashlib
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

TokenCounter = Callable[[str], int]

APPROX_CHARS_PER_TOKEN = 3.5  # rough estimate only; NOT a guaranteed bound

# Supported encodings: vocabulary URL (used only to locate tiktoken's cache file name) and the
# SHA-256 that tiktoken itself expects. cl100k_base is the encoding of all supported OpenAI
# embedding models (see config.EMBEDDING_MODEL_LIMITS).
_TIKTOKEN_VOCABS = {
    "cl100k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    ),
}


class TokenizerUnavailableError(RuntimeError):
    """Raised when the requested tokenizer cannot be used without a download."""


@dataclass(frozen=True)
class Tokenizer:
    name: str
    count: TokenCounter
    exact: bool  # True when counts match the embedding model's tokenizer


def approx_token_count(text: str) -> int:
    return math.ceil(len(text) / APPROX_CHARS_PER_TOKEN)


def tiktoken_cache_dir() -> Path:
    """Directory tiktoken reads cached vocabularies from."""
    configured = os.environ.get("TIKTOKEN_CACHE_DIR") or os.environ.get("DATA_GYM_CACHE_DIR")
    return Path(configured or os.path.join(tempfile.gettempdir(), "data-gym-cache"))


def _vocab_cache_path(encoding: str) -> Path:
    url, _ = _TIKTOKEN_VOCABS[encoding]
    return tiktoken_cache_dir() / hashlib.sha1(url.encode()).hexdigest()


def check_vocab_cache(encoding: str) -> None:
    """Verify the vocabulary is cached locally and intact, without touching the network.

    Raises ``TokenizerUnavailableError`` (with instructions) if the encoding is unsupported,
    the cache file is missing, or it fails tiktoken's own SHA-256 check. The hash is verified
    here because tiktoken would otherwise silently re-download a corrupt cache file.
    """
    if encoding not in _TIKTOKEN_VOCABS:
        supported = ", ".join(sorted(_TIKTOKEN_VOCABS))
        raise TokenizerUnavailableError(
            f"Unsupported TOKENIZER_ENCODING {encoding!r}; supported: {supported}."
        )
    path = _vocab_cache_path(encoding)
    init_command = f"python -c \"import tiktoken; tiktoken.get_encoding('{encoding}')\""
    if not path.is_file():
        raise TokenizerUnavailableError(
            f"The tiktoken vocabulary for '{encoding}' is not in the local cache "
            f"({tiktoken_cache_dir()}), and ingestion never downloads it implicitly. "
            f"Initialize it once while online with:\n  {init_command}\n"
            "or set TIKTOKEN_CACHE_DIR to a directory that already contains it. "
            "For offline unit tests only, select the estimate explicitly with TOKENIZER=approx."
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != _TIKTOKEN_VOCABS[encoding][1]:
        raise TokenizerUnavailableError(
            f"The cached tiktoken vocabulary for '{encoding}' is incomplete or corrupt "
            f"(SHA-256 mismatch): {path}. Ingestion never re-downloads implicitly. Delete "
            f"that file, then re-initialize it once while online with:\n  {init_command}"
        )


def vocab_cache_ok(encoding: str) -> bool:
    """True if ``check_vocab_cache`` passes (used to skip tests that need the real vocabulary)."""
    try:
        check_vocab_cache(encoding)
    except TokenizerUnavailableError:
        return False
    return True


def _tiktoken_tokenizer(encoding: str) -> Tokenizer:
    check_vocab_cache(encoding)
    import tiktoken  # imported lazily

    try:
        enc = tiktoken.get_encoding(encoding)
    except Exception as exc:  # tiktoken raises a variety of errors on a bad vocabulary
        raise TokenizerUnavailableError(
            f"tiktoken could not load the '{encoding}' vocabulary: {exc}"
        ) from exc
    return Tokenizer(
        name=f"tiktoken:{encoding}", count=lambda text: len(enc.encode(text)), exact=True
    )


def get_tokenizer(backend: str = "tiktoken", encoding: str = "cl100k_base") -> Tokenizer:
    """Return the configured tokenizer.

    - ``tiktoken`` (default): exact counts from a locally cached vocabulary.
    - ``approx``: character-based estimate for offline tests; never a fallback.
    """
    if backend == "tiktoken":
        return _tiktoken_tokenizer(encoding)
    if backend == "approx":
        return Tokenizer(
            name=f"approx:chars/{APPROX_CHARS_PER_TOKEN}", count=approx_token_count, exact=False
        )
    raise ValueError(f"Unknown tokenizer backend: {backend!r}")
