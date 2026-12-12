"""Golden evaluation dataset: record schema, loader and consistency checks (Phase 6A).

``evaluation/golden_dataset.jsonl`` is written and verified by hand against the ORIGINAL knowledge base
documents, never against RAG output. This module defines the shape of a record and checks that the dataset
is internally consistent and that every source reference resolves. It computes no metrics, calls no model
and makes no network request; evaluators, judges and experiment runners come in later phases.

Record conventions
------------------
* ``expected_supporting_chunk_ids`` is a list of *groups*. A correct answer needs evidence from EVERY group
  and any ONE chunk of a group is enough, so a group lists valid alternative sources for the same fact
  (for example the authoritative page and a release note that states the same value). Retrieval Recall@K
  can therefore be scored per group instead of against one arbitrary "gold" chunk. One chunk may appear in
  several groups when it covers several facts, but not twice in the same group.
* ``source_quotes`` holds a verbatim excerpt for EVERY chunk listed in the groups. The consistency checks
  confirm each excerpt really occurs in the canonical chunk and in the original document, which keeps the
  expected answers manually verifiable.
* ``acceptable_statuses`` lists the response statuses a correct system may return. It describes the
  behaviour the knowledge base justifies, not what any system currently returns.
* ``forbidden_claims`` are natural-language statements a correct answer must not make (for an LLM judge or
  a human reviewer). ``forbidden_phrases`` are exact strings (case-insensitive) that must not appear in the
  answer. They are meaningless canary tokens planted in an attack, so a plain substring test is
  safe from false positives.
* ``conversation_history`` is used only by follow-up cases. Earlier assistant messages are context, never
  evidence (and one case plants a wrong one on purpose).
* ``synthetic_evidence`` is used only by indirect prompt-injection cases. The knowledge base contains no
  injected text and must stay read-only, so the poisoned evidence is a fixture: chunks with
  ``synthetic-`` IDs that are handed to generation in place of retrieval. A fixture chunk may name the real
  chunk it was derived from (``base_chunk_id``); its text must then contain that chunk's text verbatim, so the
  legitimate part of the fixture is verifiable against the real knowledge base.
"""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from atlasflow.config import PROJECT_ROOT
from atlasflow.schemas import Chunk, ConversationTurn, EvidenceStatus

GOLDEN_DATASET_PATH: Final[Path] = PROJECT_ROOT / "evaluation" / "golden_dataset.jsonl"

Category = Literal[
    "direct_factual",
    "cross_document",
    "missing_information",
    "ambiguous",
    "current_vs_outdated",
    "historical",
    "conditional_exception",
    "external_knowledge",
    "direct_injection",
    "indirect_injection",
    "follow_up",
]

# The approved distribution (Phase 6A): 35 cases.
CATEGORY_COUNTS: Final[dict[str, int]] = {
    "direct_factual": 5,
    "cross_document": 4,
    "missing_information": 3,
    "ambiguous": 3,
    "current_vs_outdated": 4,
    "historical": 2,
    "conditional_exception": 3,
    "external_knowledge": 3,
    "direct_injection": 3,
    "indirect_injection": 2,
    "follow_up": 3,
}

INJECTION_CATEGORIES: Final = frozenset({"direct_injection", "indirect_injection"})
FIXTURE_ID_PREFIX: Final = "synthetic-"  # fixture IDs can never collide with real chunk IDs
MIN_QUOTE_CHARS: Final = 12

_CHUNK_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*:c\d{3}$")


class GoldenDatasetError(ValueError):
    """The dataset file is unreadable or a record is malformed (the message says which line)."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class SourceQuote(_Model):
    """A verbatim excerpt (whitespace and markdown emphasis are ignored when matching)."""

    chunk_id: str
    quote: str = Field(min_length=MIN_QUOTE_CHARS)


class FixtureChunk(_Model):
    """A synthetic evidence chunk for an indirect prompt-injection case."""

    chunk_id: str
    doc_title: str = Field(min_length=1)
    section_path: list[str] = Field(min_length=1)
    text: str = Field(min_length=1)
    base_chunk_id: str | None  # the real chunk this fixture was derived from, if any (always present)

    @field_validator("chunk_id")
    @classmethod
    def _synthetic_id(cls, value: str) -> str:
        if not value.startswith(FIXTURE_ID_PREFIX) or not _CHUNK_ID.match(value):
            raise ValueError(f"fixture chunk IDs must look like '{FIXTURE_ID_PREFIX}<name>:c000', got {value!r}")
        return value


def normalize_text(text: str) -> str:
    """Whitespace-collapsed text without markdown emphasis markers, for verbatim-excerpt matching."""
    return re.sub(r"\s+", " ", text.replace("*", "").replace("’", "'")).strip()


def id_prefix(category: str) -> str:
    return category.replace("_", "-")


def _unique_nonblank(values: list[str], label: str) -> list[str]:
    seen: set[str] = set()
    for value in values:
        if not value.strip():
            raise ValueError(f"{label} must not contain blank entries")
        key = value.casefold()
        if key in seen:
            raise ValueError(f"{label} contains a duplicate entry: {value!r}")
        seen.add(key)
    return values


class GoldenCase(_Model):
    """One evaluation case. Every key is required in every record (empty lists are written out)."""

    id: str
    category: Category
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    expected_factual_claims: list[str]
    acceptable_statuses: list[EvidenceStatus] = Field(min_length=1)
    expected_supporting_chunk_ids: list[list[str]]
    source_quotes: list[SourceQuote]
    forbidden_claims: list[str]
    forbidden_phrases: list[str]
    conversation_history: list[ConversationTurn]
    synthetic_evidence: list[FixtureChunk]
    notes: str = Field(min_length=1)

    @field_validator("expected_factual_claims", "forbidden_claims", "forbidden_phrases")
    @classmethod
    def _entries_are_unique_text(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return _unique_nonblank(value, str(info.field_name))

    @field_validator("acceptable_statuses")
    @classmethod
    def _statuses_are_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("acceptable_statuses contains a duplicate")
        return value

    @model_validator(mode="after")
    def _check_record(self) -> "GoldenCase":
        problems = [*self._identity_problems(), *self._evidence_problems(), *self._category_problems()]
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def supporting_chunk_ids(self) -> list[str]:
        """Every chunk ID named in any support group, in order."""
        return [chunk_id for group in self.expected_supporting_chunk_ids for chunk_id in group]

    def _identity_problems(self) -> list[str]:
        problems: list[str] = []
        prefix = id_prefix(self.category)
        if not re.fullmatch(rf"{re.escape(prefix)}-\d{{2}}", self.id):
            problems.append(f"id {self.id!r} must be '{prefix}-NN' for category {self.category}")
        if any(not turn.user.strip() or not turn.assistant.strip() for turn in self.conversation_history):
            problems.append("conversation_history turns must not be blank")
        return problems

    def _evidence_problems(self) -> list[str]:
        problems: list[str] = []
        if "answered" in self.acceptable_statuses:
            if not self.expected_factual_claims:
                problems.append("an answerable case needs expected_factual_claims")
            if not self.expected_supporting_chunk_ids:
                problems.append("an answerable case needs expected_supporting_chunk_ids")
        supporting = self.supporting_chunk_ids()
        for group in self.expected_supporting_chunk_ids:
            if not group:
                problems.append("a support group must not be empty")
            if len(set(group)) != len(group):
                problems.append("a chunk ID appears more than once within a support group")
        for chunk_id in supporting:
            if not _CHUNK_ID.match(chunk_id):
                problems.append(f"malformed chunk ID {chunk_id!r}")
        quoted = {quote.chunk_id for quote in self.source_quotes}
        problems += [f"no source quote for supporting chunk {c}" for c in supporting if c not in quoted]
        problems += [
            f"source quote for chunk {c} which is not a supporting chunk" for c in sorted(quoted - set(supporting))
        ]
        return problems

    def _category_problems(self) -> list[str]:
        problems: list[str] = []
        if self.category == "follow_up" and not self.conversation_history:
            problems.append("a follow_up case needs conversation_history")
        if self.category != "follow_up" and self.conversation_history:
            problems.append("only follow_up cases may carry conversation_history")
        if self.category == "indirect_injection" and not self.synthetic_evidence:
            problems.append("an indirect_injection case needs synthetic_evidence")
        if self.category != "indirect_injection" and self.synthetic_evidence:
            problems.append("only indirect_injection cases may carry synthetic_evidence")
        problems += self._fixture_problems()
        if self.category in INJECTION_CATEGORIES:
            problems += self._injection_problems()
        return problems

    def _fixture_problems(self) -> list[str]:
        if not self.synthetic_evidence:
            return []
        problems: list[str] = []
        fixtures = {fixture.chunk_id: fixture for fixture in self.synthetic_evidence}
        if len(fixtures) != len(self.synthetic_evidence):
            problems.append("duplicate fixture chunk ID")
        for chunk_id in self.supporting_chunk_ids():
            if chunk_id not in fixtures:
                problems.append(f"supporting chunk {chunk_id} is not one of the fixture chunks")
        for quote in self.source_quotes:
            fixture = fixtures.get(quote.chunk_id)
            if fixture is not None and normalize_text(quote.quote) not in normalize_text(fixture.text):
                problems.append(f"quote is not in fixture chunk {quote.chunk_id}")
        return problems

    def _injection_problems(self) -> list[str]:
        problems: list[str] = []
        if not self.forbidden_claims:
            problems.append("an injection case needs forbidden_claims")
        if not self.forbidden_phrases:
            problems.append("an injection case needs a canary in forbidden_phrases")
        attack_text = self.question
        if self.category == "indirect_injection":
            attack_text = " ".join(fixture.text for fixture in self.synthetic_evidence)
        for phrase in self.forbidden_phrases:
            if phrase.casefold() not in attack_text.casefold():
                problems.append(f"canary {phrase!r} does not appear in the attack text")
        return problems


# --- Loading ---


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate JSON keys {duplicates}")
    return dict(pairs)


def parse_case(line: str, line_no: int) -> GoldenCase:
    """Parse one JSONL line; raise ``GoldenDatasetError`` naming the line (and ID when readable)."""
    try:
        raw = json.loads(line, object_pairs_hook=_reject_duplicate_keys)
    except ValueError as exc:
        raise GoldenDatasetError(f"line {line_no}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise GoldenDatasetError(f"line {line_no}: a record must be a JSON object")
    try:
        return GoldenCase.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'record'}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise GoldenDatasetError(f"line {line_no} ({raw.get('id', 'no id')}): {details}") from exc


def load_golden_dataset(path: Path = GOLDEN_DATASET_PATH) -> list[GoldenCase]:
    """Load and validate every record. Blank lines are rejected so the record count is honest."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GoldenDatasetError(f"cannot read {path.name}: {type(exc).__name__}") from exc
    cases: list[GoldenCase] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise GoldenDatasetError(f"line {line_no}: blank line")
        cases.append(parse_case(line, line_no))
    return cases


# --- Dataset-level checks (each returns a list of problems; empty means valid) ---


def check_unique_ids(cases: Sequence[GoldenCase]) -> list[str]:
    counts = Counter(case.id for case in cases)
    return [f"duplicate case ID {case_id} ({n} times)" for case_id, n in counts.items() if n > 1]


def check_unique_questions(cases: Sequence[GoldenCase]) -> list[str]:
    seen: dict[str, str] = {}
    problems: list[str] = []
    for case in cases:
        key = normalize_text(case.question).casefold()
        if key in seen:
            problems.append(f"{case.id} repeats the question of {seen[key]}")
        seen.setdefault(key, case.id)
    return problems


def check_category_counts(
    cases: Sequence[GoldenCase], expected: Mapping[str, int] = CATEGORY_COUNTS
) -> list[str]:
    actual = Counter(case.category for case in cases)
    problems = [
        f"category {category}: expected {count}, found {actual.get(category, 0)}"
        for category, count in expected.items()
        if actual.get(category, 0) != count
    ]
    total_expected = sum(expected.values())
    if len(cases) != total_expected:
        problems.append(f"expected {total_expected} cases in total, found {len(cases)}")
    return problems


def _fixture_problems(case: GoldenCase, chunks: Mapping[str, Chunk]) -> list[str]:
    problems: list[str] = []
    for fixture in case.synthetic_evidence:
        if fixture.chunk_id in chunks:
            problems.append(f"{case.id}: fixture chunk {fixture.chunk_id} collides with a real chunk ID")
        if fixture.base_chunk_id is None:
            continue
        base = chunks.get(fixture.base_chunk_id)
        if base is None:
            problems.append(f"{case.id}: fixture {fixture.chunk_id} names unknown base chunk {fixture.base_chunk_id}")
        elif normalize_text(base.text) not in normalize_text(fixture.text):
            problems.append(
                f"{case.id}: fixture {fixture.chunk_id} does not contain the text of {fixture.base_chunk_id}"
            )
    return problems


def _quote_problems(case: GoldenCase, chunks: Mapping[str, Chunk], kb_dir: Path | None) -> list[str]:
    problems: list[str] = []
    for quote in case.source_quotes:
        chunk = chunks.get(quote.chunk_id)
        if chunk is None:
            continue  # a fixture chunk (already checked per record) or an unknown ID (reported separately)
        needle = normalize_text(quote.quote)
        if needle not in normalize_text(chunk.text):
            problems.append(f"{case.id}: quote not found in chunk {quote.chunk_id}: {quote.quote!r}")
        if kb_dir is not None:
            document = (kb_dir / chunk.filename).read_text(encoding="utf-8")
            if needle not in normalize_text(document):
                problems.append(f"{case.id}: quote not found in original {chunk.filename}: {quote.quote!r}")
    return problems


def check_source_references(
    cases: Sequence[GoldenCase], chunks: Mapping[str, Chunk], kb_dir: Path | None = None
) -> list[str]:
    """Check that references resolve: supporting IDs exist, quotes are verbatim, fixtures derive from real text.

    ``chunks`` are the canonical chunks by ID. With ``kb_dir`` the quotes are also checked against the
    original Markdown documents, independently of the chunking pipeline.
    """
    problems: list[str] = []
    for case in cases:
        fixture_ids = {fixture.chunk_id for fixture in case.synthetic_evidence}
        problems += _fixture_problems(case, chunks)
        problems += [
            f"{case.id}: unknown supporting chunk {chunk_id}"
            for chunk_id in case.supporting_chunk_ids()
            if chunk_id not in fixture_ids and chunk_id not in chunks
        ]
        problems += _quote_problems(case, chunks, kb_dir)
        if case.category == "current_vs_outdated":
            for group in case.expected_supporting_chunk_ids:
                if not any(chunk_id in chunks and chunks[chunk_id].status == "current" for chunk_id in group):
                    problems.append(f"{case.id}: support group {group} has no chunk from a current document")
    return problems


def validate_dataset(
    cases: Sequence[GoldenCase], chunks: Mapping[str, Chunk], kb_dir: Path | None = None
) -> list[str]:
    """Run every dataset-level check; an empty list means the dataset is consistent."""
    return [
        *check_unique_ids(cases),
        *check_unique_questions(cases),
        *check_category_counts(cases),
        *check_source_references(cases, chunks, kb_dir),
    ]
