"""Local BM25 keyword retrieval over the canonical chunks.

The index is built in memory from ``embedding_text`` (heading breadcrumb + text, the same
text that is embedded), so no extra database or index service is needed. Questions and
chunks go through one ``tokenize`` function, so they are always tokenized the same way.

Tokenization keeps what matters for policy questions:
- identifiers, dates, versions and numbers stay whole *and* are also split into parts
  (``2026-01-15`` -> ``2026-01-15``, ``2026``, ``01``, ``15``; ``billing-admin`` ->
  ``billing-admin``, ``billing``, ``admin``);
- thousands separators are removed (``1,000`` -> ``1000``);
- only plain English function words are dropped; negations and modals (``not``, ``only``,
  ``must``, ``unless``, ``except``) are kept because they change policy meaning;
- a light plural fold (``limits`` -> ``limit``) is applied identically to queries and chunks.

BM25 scores are raw and unbounded. They are never compared with dense similarity scores;
the two rankings are combined by rank in ``retrieval.fusion``. A chunk with no lexical
overlap scores zero and is never returned.
"""

import logging
import re
from collections import Counter
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from atlasflow.chunk_store import LoadedChunks, get_canonical_chunks
from atlasflow.config import Settings
from atlasflow.errors import KnowledgeBaseDataError
from atlasflow.schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

# Letters/digits, optionally joined by separators that occur inside identifiers and dates.
_TOKEN = re.compile(r"[a-z0-9]+(?:[._:/@%-][a-z0-9]+)*")
_PART_SEPARATORS = re.compile(r"[._:/@%-]")
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

STOPWORDS: frozenset[str] = frozenset(
    "a an the is are was were be been being am do does did doing of to in on at for by with and or "
    "what which who whom how when where why i we you he she it its this that these those there "
    "their they them my our your me us as from about any some would could should can will".split()
)


def _fold_plural(word: str) -> str:
    if word.isdigit() or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercased, stopword-free tokens; compound identifiers are kept whole and split."""
    tokens: list[str] = []
    for match in _TOKEN.findall(_THOUSANDS_SEPARATOR.sub("", text.lower())):
        parts = _PART_SEPARATORS.split(match)
        if len(parts) > 1:
            tokens.append(match)
        for part in parts:
            if part in STOPWORDS:
                continue
            folded = _fold_plural(part)
            if folded not in STOPWORDS:
                tokens.append(folded)
    return tokens


class Bm25Index:
    """BM25 (Okapi) index over a fixed list of chunks."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        corpus = [tokenize(chunk.embedding_text) for chunk in self._chunks]
        if not any(corpus):
            raise KnowledgeBaseDataError("The chunks contain no indexable text for keyword search")
        self._bm25 = BM25Okapi(corpus)
        self._document_frequency: Counter[str] = Counter(
            token for tokens in corpus for token in set(tokens)
        )
        terms_by_doc: dict[str, set[str]] = {}
        for chunk, tokens in zip(self._chunks, corpus, strict=True):
            terms_by_doc.setdefault(chunk.doc_id, set()).update(tokens)
        self._document_spread: Counter[str] = Counter(t for terms in terms_by_doc.values() for t in terms)
        self._document_count = len(terms_by_doc)

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def document_count(self) -> int:
        """Number of distinct documents in the index."""
        return self._document_count

    def document_frequency(self, token: str) -> int:
        """Number of chunks containing ``token`` (as produced by ``tokenize``)."""
        return self._document_frequency.get(token, 0)

    def document_spread(self, token: str) -> int:
        """Number of distinct documents containing ``token``."""
        return self._document_spread.get(token, 0)

    def scores(self, query: str) -> dict[str, float]:
        """BM25 score per chunk ID, only for chunks with a positive score (lexical overlap)."""
        query_tokens = list(dict.fromkeys(tokenize(query)))  # repeated query words add nothing
        if not query_tokens:
            return {}
        raw = self._bm25.get_scores(query_tokens)
        return {
            chunk.chunk_id: float(score)
            for chunk, score in zip(self._chunks, raw, strict=True)
            if score > 0
        }

    def search(
        self, query: str, top_k: int, *, scores: dict[str, float] | None = None
    ) -> list[RetrievedChunk]:
        """Top ``top_k`` chunks by score, best first. Ties break by corpus order (deterministic).

        ``scores`` may be the result of ``self.scores(query)`` when the caller already has it.
        """
        scored = scores if scores is not None else self.scores(query)
        order = {chunk.chunk_id: position for position, chunk in enumerate(self._chunks)}
        ranked = sorted(scored, key=lambda chunk_id: (-scored[chunk_id], order[chunk_id]))[:top_k]
        by_id = {chunk.chunk_id: chunk for chunk in self._chunks}
        return [
            RetrievedChunk(rank=rank, score=scored[chunk_id], chunk=by_id[chunk_id])
            for rank, chunk_id in enumerate(ranked, start=1)
        ]


# One index per loaded corpus, keyed by the hash of chunks.jsonl, so it is rebuilt exactly when
# the chunks change and reused for the lifetime of the process otherwise.
_cache: dict[str, Bm25Index] = {}


def get_bm25_index(chunks: LoadedChunks) -> Bm25Index:
    index = _cache.get(chunks.file_sha256)
    if index is None:
        _cache.clear()
        index = _cache[chunks.file_sha256] = Bm25Index(chunks.chunks)
        logger.info("Built BM25 index over %d chunks", index.size)
    return index


def retrieve_bm25(
    query: str,
    settings: Settings,
    *,
    chunks: LoadedChunks | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Return the top-``BM25_TOP_K`` chunks for ``query`` (fewer when little overlaps)."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    canonical = chunks if chunks is not None else get_canonical_chunks(settings.artifacts_dir)
    return get_bm25_index(canonical).search(query, top_k or settings.bm25_top_k)
