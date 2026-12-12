"""Adaptive evidence selection: topic-specific authority, temporal awareness, bounded expansion.

Everything here is deterministic and works only from data the project already has: the canonical
chunks and the curated document manifest. Nothing is hardcoded for particular questions or
documents, and no relation or precedence rule is invented: a document is "governing" for another
only when the manifest says so (``defers_to``, ``superseded_by``, ``authoritative_over``,
``supersedes``). ``see_also`` is a plain cross-reference, not precedence, and is not used.

Relevance and authority stay separate:
- *Which* chunks are candidates is decided by retrieval (dense + BM25 + RRF + reranking).
  This module never changes those scores.
- Authority is topic-specific. A document that is authoritative for some topics is treated as
  authoritative for a question only if the question shares a distinctive term (one found in at
  most ``DISTINCTIVE_DF_FRACTION`` of all chunks) with the document's ``authoritative_for`` topics.
- Authority and document status affect only (a) which few extra chunks are added, (b) which
  evidence is protected from truncation, and (c) the order evidence is presented in.
- An extra chunk is added only if it is specific to the question: its own headings or text share a
  *topical* term with the search query (``topical_terms``). A manifest relation, a "Note" heading,
  a plan name or membership of the candidate pool is never enough on its own.
- Historical chunks are never removed. For a question that is explicitly historical, nothing is
  re-ordered and no governing (newer) source is added.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from atlasflow.chunk_store import LoadedChunks
from atlasflow.config import Settings
from atlasflow.errors import KnowledgeBaseDataError
from atlasflow.ingestion.manifest import ManifestError, load_manifest
from atlasflow.retrieval.bm25 import Bm25Index, tokenize
from atlasflow.schemas import (
    Chunk,
    DocumentMeta,
    EvidenceAssessment,
    ExpansionDecision,
    ExpansionKind,
    Manifest,
    SelectionOrigin,
    TemporalIntent,
)

logger = logging.getLogger(__name__)

# Manifest relations that express precedence (which source governs which).
PRECEDENCE_RELATIONS = frozenset({"defers_to", "superseded_by", "authoritative_over", "supersedes"})
# A term is "distinctive" when it occurs in at most this fraction of all chunks.
DISTINCTIVE_DF_FRACTION = 0.15
# Qualifiers that describe the kind or timing of a value rather than the topic of authority.
_TOPIC_NEUTRAL_TERMS = frozenset({"current", "latest", "now", "today", "default"})
# A chunk outside the fused candidate list counts as relevant only with a strong keyword match.
_LEXICAL_RELEVANCE_FRACTION = 0.5
# A term found in more than this fraction of all DOCUMENTS is cross-cutting (a plan name, a role, "API"):
# sharing it says nothing about what a question is about, so it cannot make a chunk question-specific.
CROSS_CUTTING_DOC_FRACTION = 1 / 3

_CURRENT_CUES = re.compile(
    r"\b(current(ly)?|now|today|latest|presently|at present|right now|nowadays)\b", re.IGNORECASE
)
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_HISTORICAL_CUES = re.compile(
    r"\b(previous(ly)?|formerly|former|used to|originally|at the time|in the past|"
    r"histor(ical|ically)|legacy|superseded|replaced|back then|what changed)\b"
    rf"|\b({_MONTHS})\s+20\d{{2}}\b|\b20\d{{2}}-\d{{2}}\b",
    re.IGNORECASE,
)
_EXCEPTION_HEADING = re.compile(
    r"overrid|exception|contract|condition|limitation|restriction|caveat|\bnotes?\b", re.IGNORECASE
)
_EXCEPTION_TEXT = re.compile(r"\b(unless|except|exceptions?|overrides?|overridden|contractual)\b", re.IGNORECASE)


# --- Source catalog (manifest relations) ---


@dataclass(frozen=True)
class Governing:
    doc_id: str
    description: str  # human-readable manifest relation, with its provenance


class SourceCatalog:
    """Read-only view of the curated manifest used for authority and relation lookups."""

    def __init__(self, manifest: Manifest) -> None:
        self._docs: dict[str, DocumentMeta] = {doc.doc_id: doc for doc in manifest.documents}

    def meta(self, doc_id: str) -> DocumentMeta | None:
        return self._docs.get(doc_id)

    def governing(self, doc_id: str) -> list[Governing]:
        """Documents the manifest says take precedence over ``doc_id``, in manifest order."""
        found: dict[str, Governing] = {}
        own = self._docs.get(doc_id)
        for rel in own.related_documents if own else []:
            if rel.relation in ("defers_to", "superseded_by") and rel.doc_id in self._docs:
                found.setdefault(
                    rel.doc_id,
                    Governing(rel.doc_id, f"{doc_id} {rel.relation} {rel.doc_id} ({rel.basis})"),
                )
        for other in self._docs.values():
            for rel in other.related_documents:
                if rel.doc_id == doc_id and rel.relation in ("authoritative_over", "supersedes"):
                    found.setdefault(
                        other.doc_id,
                        Governing(other.doc_id, f"{other.doc_id} {rel.relation} {doc_id} ({rel.basis})"),
                    )
        return list(found.values())

    def precedence_between(self, doc_a: str, doc_b: str) -> bool:
        """True if the manifest records a precedence relation between the two documents."""
        return any(g.doc_id == doc_b for g in self.governing(doc_a)) or any(
            g.doc_id == doc_a for g in self.governing(doc_b)
        )

    def precedence_relations(self, doc_id: str) -> list[tuple[str, str, str]]:
        """``(relation, other_doc_id, basis)`` for the document's own precedence relations."""
        own = self._docs.get(doc_id)
        return [
            (rel.relation, rel.doc_id, rel.basis)
            for rel in (own.related_documents if own else [])
            if rel.relation in PRECEDENCE_RELATIONS
        ]


_catalog_cache: dict[tuple[str, int, int], SourceCatalog] = {}


def get_source_catalog(settings: Settings) -> SourceCatalog:
    """Load the manifest (cached until the file changes). Raises ``KnowledgeBaseDataError``."""
    path = settings.manifest_path
    try:
        stat = path.stat()
    except OSError as exc:
        raise KnowledgeBaseDataError("The document manifest is unavailable") from exc
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if key not in _catalog_cache:
        try:
            catalog = SourceCatalog(load_manifest(path))
        except ManifestError as exc:
            raise KnowledgeBaseDataError("The document manifest is invalid") from exc
        _catalog_cache.clear()
        _catalog_cache[key] = catalog
    return _catalog_cache[key]


def chunks_by_document(chunks: LoadedChunks) -> dict[str, list[Chunk]]:
    """Chunks grouped by document, in document order."""
    grouped: dict[str, list[Chunk]] = {}
    for chunk in sorted(chunks.chunks, key=lambda c: (c.doc_id, c.chunk_index, c.part_index)):
        grouped.setdefault(chunk.doc_id, []).append(chunk)
    return grouped


# --- Temporal intent (cheap heuristic used before the LLM assessment) ---


def detect_temporal_intent(question: str) -> TemporalIntent:
    """``historical`` / ``current`` only when the question says so explicitly; else ``unspecified``.

    A question with both kinds of cue asks about both periods, so it is ``unspecified`` and
    neither is demoted. The later evidence assessment makes the final, semantic judgement.
    """
    current = bool(_CURRENT_CUES.search(question))
    historical = bool(_HISTORICAL_CUES.search(question))
    if historical and not current:
        return "historical"
    if current and not historical:
        return "current"
    return "unspecified"


# --- Topic-specific authority ---


def authority_applies(chunk: Chunk, query: str, index: Bm25Index) -> bool:
    """True if ``chunk`` comes from a document authoritative for a topic this query is about.

    The document must be classified ``authoritative`` AND the query must share at least one
    distinctive term with the document's ``authoritative_for`` topics. This is a lexical signal,
    not proof; the evidence shown to the model states the document's actual authority scope.
    """
    if chunk.authority_level != "authoritative" or not chunk.authoritative_for:
        return False
    topic_terms = {t for topic in chunk.authoritative_for for t in tokenize(topic)} - _TOPIC_NEUTRAL_TERMS
    limit = DISTINCTIVE_DF_FRACTION * index.size
    return any(index.document_frequency(t) <= limit for t in topic_terms & set(tokenize(query)))


def own_terms(chunk: Chunk) -> frozenset[str]:
    """Terms of the chunk's own section headings and text, WITHOUT the document title.

    Every chunk of a document carries its title, so matching on it would make a whole document look
    relevant because one broad word ("data", "support") is in its name.
    """
    return frozenset(tokenize(" ".join(chunk.section_path[1:]) + "\n" + chunk.text))


def topical_terms(text: str, index: Bm25Index) -> frozenset[str]:
    """Terms of ``text`` that name a topic rather than a plan, role or product-wide word.

    A term is topical when it exists in the corpus, is rare among chunks (at most
    ``DISTINCTIVE_DF_FRACTION``), is not spread over more than ``CROSS_CUTTING_DOC_FRACTION`` of the
    documents, and is not a neutral qualifier such as "current". Computed from the corpus itself, so
    plan names and similar words are excluded without naming any of them.
    """
    chunk_limit = DISTINCTIVE_DF_FRACTION * index.size
    document_limit = max(1.0, CROSS_CUTTING_DOC_FRACTION * index.document_count)
    return frozenset(
        term
        for term in tokenize(text)
        if term not in _TOPIC_NEUTRAL_TERMS
        and 0 < index.document_frequency(term) <= chunk_limit
        and index.document_spread(term) <= document_limit
    )


# --- Evidence items and bounded expansion ---


@dataclass(frozen=True)
class EvidenceItem:
    """A chunk selected as evidence, with how and why it was selected."""

    chunk: Chunk
    origin: SelectionOrigin
    reasons: tuple[str, ...]
    kind: ExpansionKind | None = None  # set for expansion chunks


def seed_items(chunks: Sequence[Chunk], *, retry: bool = False) -> list[EvidenceItem]:
    origin: SelectionOrigin = "retry_seed" if retry else "seed"
    reason = "retry search result" if retry else "top reranked/fused search result"
    return [EvidenceItem(chunk, origin, (reason,)) for chunk in chunks]


def plan_expansions(
    seeds: Sequence[Chunk],
    *,
    catalog: SourceCatalog,
    docs: Mapping[str, Sequence[Chunk]],
    index: Bm25Index,
    query: str,
    pool_rank: Mapping[str, int],
    lexical: Mapping[str, float],
    temporal_intent: TemporalIntent,
    max_expansions: int,
    retry: bool = False,
) -> tuple[list[EvidenceItem], list[ExpansionDecision]]:
    """Choose at most ``max_expansions`` extra chunks for ``seeds`` and record every decision.

    Priority: (1) the best relevant chunk of each *governing* document the manifest names for a
    seed's document (skipped for explicitly historical questions); (2) relevant sections of the
    same documents that hold exceptions, conditions or contractual overrides; (3) the parent
    section of deep (H3) seeds. Whole documents are never pulled in.

    Every expansion must be specific to the question: the chunk's own headings or text (not its
    document title) have to share at least one ``topical_terms`` term of ``query`` (a plan name or
    other cross-cutting word is not enough, and a manifest relation or a "Note" heading alone proves
    nothing). Governing and exception
    candidates, which come from other chunks of a document, must in addition be among the fused
    candidates or have a strong keyword match. A candidate that fails is recorded as not admitted.
    """
    origin: SelectionOrigin = "retry_expansion" if retry else "expansion"
    seen = {chunk.chunk_id for chunk in seeds}
    seed_docs = list(dict.fromkeys(chunk.doc_id for chunk in seeds))
    max_lexical = max(lexical.values(), default=0.0)
    topical = topical_terms(query, index)
    decisions: list[ExpansionDecision] = []

    def on_topic(chunk: Chunk) -> bool:
        return bool(topical & own_terms(chunk))

    def relevant(chunk: Chunk) -> bool:
        if not on_topic(chunk):
            return False
        if chunk.chunk_id in pool_rank:
            return True
        return max_lexical > 0 and lexical.get(chunk.chunk_id, 0.0) >= _LEXICAL_RELEVANCE_FRACTION * max_lexical

    def relevance_key(chunk: Chunk) -> tuple[int, float, str]:
        return (pool_rank.get(chunk.chunk_id, 10**6), -lexical.get(chunk.chunk_id, 0.0), chunk.chunk_id)

    def best(candidates: Sequence[Chunk]) -> Chunk | None:
        usable = [c for c in candidates if c.chunk_id not in seen and relevant(c)]
        return min(usable, key=relevance_key) if usable else None

    proposals: list[tuple[ExpansionKind, Chunk, str]] = []
    proposed: set[str] = set()

    def propose(kind: ExpansionKind, chunk: Chunk, reason: str) -> None:
        if chunk.chunk_id not in proposed:
            proposed.add(chunk.chunk_id)
            proposals.append((kind, chunk, reason))

    anchor_docs = list(seed_docs)
    if temporal_intent != "historical":
        for doc_id in seed_docs:
            for governing in catalog.governing(doc_id):
                if governing.doc_id in seed_docs:
                    continue  # the governing source is already represented among the seeds
                chunk = best(docs.get(governing.doc_id, ()))
                if chunk is None:
                    decisions.append(
                        ExpansionDecision(
                            doc_id=governing.doc_id,
                            chunk_id=None,
                            kind="governing_source",
                            admitted=False,
                            detail=f"{governing.description}: no chunk relevant to this question",
                        )
                    )
                    continue
                propose("governing_source", chunk, f"governing source: {governing.description}")
                if governing.doc_id not in anchor_docs:
                    anchor_docs.append(governing.doc_id)

    for doc_id in anchor_docs:
        with_cue = [
            c
            for c in docs.get(doc_id, ())
            if c.chunk_id not in seen and c.chunk_id not in proposed and _has_exception_cue(c)
        ]
        siblings = [c for c in with_cue if relevant(c)]
        if siblings:
            chunk = min(siblings, key=relevance_key)
            propose("exception_or_condition", chunk, f"exception, condition or override section in {doc_id}")
        elif with_cue:
            decisions.append(
                ExpansionDecision(
                    doc_id=doc_id,
                    chunk_id=None,
                    kind="exception_or_condition",
                    admitted=False,
                    detail=f"{len(with_cue)} exception-like section(s) in {doc_id}, none relevant to this question",
                )
            )

    for seed in seeds:
        if len(seed.section_path) >= 3:
            parent_path = seed.section_path[:-1]
            parent = next((c for c in docs.get(seed.doc_id, ()) if c.section_path == parent_path), None)
            if parent is None or parent.chunk_id in seen or parent.chunk_id in proposed:
                continue
            if on_topic(parent):
                propose("parent_context", parent, f"parent section of {seed.chunk_id}")
            elif not any(d.chunk_id == parent.chunk_id for d in decisions):
                decisions.append(
                    ExpansionDecision(
                        doc_id=parent.doc_id,
                        chunk_id=parent.chunk_id,
                        kind="parent_context",
                        admitted=False,
                        detail=f"parent section of {seed.chunk_id}: not specific to this question",
                    )
                )

    items: list[EvidenceItem] = []
    for kind, chunk, reason in proposals:
        admitted = len(items) < max_expansions
        decisions.append(
            ExpansionDecision(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                kind=kind,
                admitted=admitted,
                detail=reason if admitted else f"{reason} (not admitted: expansion budget of {max_expansions})",
            )
        )
        if admitted:
            items.append(EvidenceItem(chunk, origin, (reason,), kind))
    return items, decisions


def _has_exception_cue(chunk: Chunk) -> bool:
    heading = chunk.section_path[-1] if len(chunk.section_path) > 1 else ""
    return bool(_EXCEPTION_HEADING.search(heading) or _EXCEPTION_TEXT.search(chunk.text))


# --- Final context assembly under a size and token budget ---


@dataclass(frozen=True)
class AssembledContext:
    items: list[EvidenceItem]  # admitted evidence, in the order it is presented to the model
    protected_ids: frozenset[str]
    dropped: list[tuple[str, str]]  # (chunk_id, reason) for evidence that did not fit
    protected_dropped: bool  # True if protected evidence itself exceeded the size cap


def _merge_duplicates(items: Sequence[EvidenceItem]) -> list[EvidenceItem]:
    unique: dict[str, EvidenceItem] = {}
    for item in items:
        existing = unique.get(item.chunk.chunk_id)
        if existing is None:
            unique[item.chunk.chunk_id] = item
        else:
            extra = tuple(r for r in item.reasons if r not in existing.reasons)
            unique[item.chunk.chunk_id] = replace(existing, reasons=existing.reasons + extra)
    return list(unique.values())


def _protected_ids(
    items: Sequence[EvidenceItem], catalog: SourceCatalog, assessment: EvidenceAssessment | None
) -> frozenset[str]:
    """Evidence needed to resolve a conflict between sources.

    Governing-source expansions (they are only added when specific to the question), the search
    results from two documents the manifest relates by precedence (both sides of a supersession or
    deference), and chunks the assessment flagged as conflicting. Exception and parent-context
    expansions are NOT protected just because their document is part of such a pair: they compete
    for space like other evidence unless the assessment marks them relevant or conflicting.
    """
    core = [item for item in items if item.kind in (None, "governing_source")]
    present_docs = sorted({item.chunk.doc_id for item in core})
    related_docs = {
        doc
        for i, doc_a in enumerate(present_docs)
        for doc_b in present_docs[i + 1 :]
        if catalog.precedence_between(doc_a, doc_b)
        for doc in (doc_a, doc_b)
    }
    protected = {
        item.chunk.chunk_id
        for item in core
        if item.kind == "governing_source" or item.chunk.doc_id in related_docs
    }
    if assessment is not None:
        protected |= set(assessment.conflicting_chunk_ids)
    return frozenset(protected & {item.chunk.chunk_id for item in items})


def assemble_context(
    items: Sequence[EvidenceItem],
    *,
    catalog: SourceCatalog,
    max_chunks: int,
    token_budget: int,
    temporal_intent: TemporalIntent,
    authoritative_ids: frozenset[str] = frozenset(),
    assessment: EvidenceAssessment | None = None,
) -> AssembledContext:
    """Deduplicate, apply the evidence budget, then order the evidence for presentation.

    Admission priority (lowest number first): 0 protected conflict-resolving evidence; 1 chunks the
    assessment judged relevant; 2 other search results; 3 exception/condition sections; 4 parent
    sections. Within a class, chunks found by a retry come first (they target a known gap), then
    original order. ``max_chunks`` is a hard cap; ``token_budget`` limits the summed ``token_count``
    of non-protected chunks (the first chunk is always admitted). Protected evidence is dropped only
    if it alone exceeds ``max_chunks``, and that is reported, never silent.

    Presentation order: unless the question is explicitly historical, current chunks that come from
    a document authoritative for the question's topic go first, other current chunks next, and
    historical chunks last. Nothing is removed by this ordering and it never alters scores.
    """
    merged = _merge_duplicates(items)
    protected = _protected_ids(merged, catalog, assessment)
    relevant = set(assessment.relevant_chunk_ids) if assessment is not None else set()

    def priority(position: int, item: EvidenceItem) -> tuple[int, int, int]:
        chunk_id = item.chunk.chunk_id
        if chunk_id in protected:
            tier = 0
        elif chunk_id in relevant:
            tier = 1
        elif item.kind is None:
            tier = 2
        else:
            tier = 3 if item.kind == "exception_or_condition" else 4
        return (tier, 0 if item.origin.startswith("retry") else 1, position)

    admitted: list[tuple[int, EvidenceItem]] = []
    dropped: list[tuple[str, str]] = []
    protected_dropped = False
    tokens = 0
    for position, item in sorted(enumerate(merged), key=lambda pair: priority(*pair)):
        chunk_id = item.chunk.chunk_id
        if len(admitted) >= max_chunks:
            dropped.append((chunk_id, "evidence size limit"))
            protected_dropped = protected_dropped or chunk_id in protected
        elif admitted and chunk_id not in protected and tokens + item.chunk.token_count > token_budget:
            dropped.append((chunk_id, "evidence token budget"))
        else:
            admitted.append((position, item))
            tokens += item.chunk.token_count

    def presentation(pair: tuple[int, EvidenceItem]) -> tuple[int, int]:
        position, item = pair
        if temporal_intent == "historical" or item.chunk.status == "historical":
            return (0 if temporal_intent == "historical" else 2, position)
        return (0 if item.chunk.chunk_id in authoritative_ids else 1, position)

    ordered = [item for _, item in sorted(admitted, key=presentation)]
    return AssembledContext(ordered, protected, dropped, protected_dropped)
