"""Token counting for chunk size limits.

The default backend is ``tiktoken`` with ``cl100k_base`` (the encoding used by
``text-embedding-3-small``), which gives exact token counts.

tiktoken downloads its vocabulary on first use. To keep ingestion and tests
network-independent, this module only uses a vocabulary that is already in
tiktoken's local cache. If it is missing, ``TokenizerUnavailableError`` is
raised with instructions: there is no silent fallback to estimated counts.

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

_TIKTOKEN_VOCAB_URLS = {
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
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


def _tiktoken_vocab_cached(encoding: str) -> bool:
    """Check tiktoken's local cache without touching the network."""
    url = _TIKTOKEN_VOCAB_URLS.get(encoding)
    if url is None:
        return False
    return (tiktoken_cache_dir() / hashlib.sha1(url.encode()).hexdigest()).exists()


def _unavailable_message(encoding: str) -> str:
    supported = ", ".join(sorted(_TIKTOKEN_VOCAB_URLS))
    if encoding not in _TIKTOKEN_VOCAB_URLS:
        return f"Unsupported TOKENIZER_ENCODING {encoding!r}; supported: {supported}."
    return (
        f"The tiktoken vocabulary for '{encoding}' is not in the local cache "
        f"({tiktoken_cache_dir()}), and ingestion never downloads it implicitly. "
        "Initialize it once while online with:\n"
        f"  python -c \"import tiktoken; tiktoken.get_encoding('{encoding}')\"\n"
        "or set TIKTOKEN_CACHE_DIR to a directory that already contains it. "
        "For offline unit tests only, select the estimate explicitly with TOKENIZER=approx."
    )


def _tiktoken_tokenizer(encoding: str) -> Tokenizer:
    if not _tiktoken_vocab_cached(encoding):
        raise TokenizerUnavailableError(_unavailable_message(encoding))
    import tiktoken  # imported lazily

    enc = tiktoken.get_encoding(encoding)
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
