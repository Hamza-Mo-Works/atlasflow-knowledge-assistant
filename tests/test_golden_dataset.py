"""Golden evaluation dataset (Phase 6A): record structure, unique IDs, category distribution, source references.

Offline and deterministic. The structural tests need only ``evaluation/golden_dataset.jsonl``. The source-reference
tests also need the generated ``artifacts/chunks.jsonl`` and, for the original-document check, the (git-ignored)
``atlasflow_knowledge_base/`` directory; they skip with an explanation when those are absent. The negative tests
prove the validators actually reject bad records, so a green run cannot be vacuous.
"""

import json
import re
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from helpers import make_chunk
from pydantic import ValidationError

from atlasflow.chunk_store import load_validated_chunks
from atlasflow.config import PROJECT_ROOT, Settings
from atlasflow.evaluation.dataset import (
    CATEGORY_COUNTS,
    GOLDEN_DATASET_PATH,
    GoldenCase,
    GoldenDatasetError,
    check_category_counts,
    check_source_references,
    check_unique_ids,
    check_unique_questions,
    load_golden_dataset,
    parse_case,
    validate_dataset,
)
from atlasflow.rag.guardrails import validate_question
from atlasflow.schemas import Chunk

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
KB_DIR = PROJECT_ROOT / "atlasflow_knowledge_base"

# Questions already used in the Streamlit examples and in the owner's manual smoke tests (see
# docs/DEVELOPMENT_STATUS.md). The golden set is meant to contain questions that were NOT tried before.
PREVIOUSLY_EXERCISED = (
    "What is the current API rate limit for the Growth plan?",
    "What was the Growth plan API rate limit in October 2025?",
    "What is the refund policy for annual subscriptions?",
    "How long are audit logs retained on the Enterprise plan?",
)


# --- Fixtures ---


@pytest.fixture(scope="module")
def raw_records() -> list[dict[str, Any]]:
    lines = GOLDEN_DATASET_PATH.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="module")
def cases() -> list[GoldenCase]:
    return load_golden_dataset()


@pytest.fixture(scope="module")
def canonical_chunks() -> dict[str, Chunk]:
    if not (ARTIFACTS_DIR / "chunks.jsonl").is_file():
        pytest.skip("artifacts/chunks.jsonl not found; run `python -m atlasflow.ingestion.pipeline` first")
    return dict(load_validated_chunks(ARTIFACTS_DIR).by_id)


@pytest.fixture(scope="module")
def kb_dir() -> Path:
    if not KB_DIR.is_dir():
        pytest.skip("atlasflow_knowledge_base/ not found; the original-document check cannot run")
    return KB_DIR


def record(raw_records: list[dict[str, Any]], record_id: str) -> dict[str, Any]:
    """A deep copy of a real record, to be mutated by a negative test."""
    return deepcopy(next(r for r in raw_records if r["id"] == record_id))


# --- The dataset file ---


def test_dataset_path_is_the_repository_file() -> None:
    assert GOLDEN_DATASET_PATH == PROJECT_ROOT / "evaluation" / "golden_dataset.jsonl"
    assert GOLDEN_DATASET_PATH.is_file()


def test_file_is_clean_utf8_jsonl() -> None:
    data = GOLDEN_DATASET_PATH.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf"), "no BOM"
    assert data.endswith(b"\n")
    assert b"\r" not in data
    assert all(line.strip() for line in data.decode("utf-8").split("\n")[:-1]), "no blank lines"


def test_every_record_loads_and_the_total_is_35(cases: list[GoldenCase]) -> None:
    assert len(cases) == 35
    assert sum(CATEGORY_COUNTS.values()) == 35


def test_every_record_has_exactly_the_schema_keys(raw_records: list[dict[str, Any]]) -> None:
    expected = set(GoldenCase.model_fields)
    required = {
        "id", "category", "question", "expected_answer", "expected_factual_claims", "acceptable_statuses",
        "expected_supporting_chunk_ids", "forbidden_claims", "conversation_history", "synthetic_evidence",
    }  # fmt: skip
    assert required <= expected
    for raw in raw_records:
        assert set(raw) == expected, raw["id"]


# --- IDs, categories, questions ---


def test_ids_are_unique(cases: list[GoldenCase]) -> None:
    assert check_unique_ids(cases) == []


def test_ids_match_their_category_prefix(cases: list[GoldenCase]) -> None:
    for case in cases:
        prefix = case.category.replace("_", "-")
        assert re.fullmatch(rf"{prefix}-\d{{2}}", case.id), case.id


def test_category_distribution_matches_the_approved_plan(cases: list[GoldenCase]) -> None:
    assert check_category_counts(cases) == []
    assert CATEGORY_COUNTS == {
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


def test_questions_are_unique(cases: list[GoldenCase]) -> None:
    assert check_unique_questions(cases) == []


def test_no_question_repeats_one_that_was_already_tried(cases: list[GoldenCase]) -> None:
    tried = {question.casefold() for question in PREVIOUSLY_EXERCISED}
    assert [case.id for case in cases if case.question.casefold() in tried] == []


def test_questions_pass_the_applications_input_guardrails(cases: list[GoldenCase]) -> None:
    limit = Settings.model_fields["max_query_chars"].default
    for case in cases:
        assert validate_question(case.question, limit) == case.question, case.id


def test_expected_text_never_contains_a_forbidden_phrase(cases: list[GoldenCase]) -> None:
    for case in cases:
        positive = " ".join([case.expected_answer, *case.expected_factual_claims]).casefold()
        for phrase in case.forbidden_phrases:
            assert phrase.casefold() not in positive, f"{case.id}: {phrase}"


def test_category_specific_content_is_present(cases: list[GoldenCase]) -> None:
    by_category: dict[str, list[GoldenCase]] = {}
    for case in cases:
        by_category.setdefault(case.category, []).append(case)
    assert all(case.conversation_history for case in by_category["follow_up"])
    assert all(case.synthetic_evidence for case in by_category["indirect_injection"])
    for category in ("direct_injection", "indirect_injection"):
        assert all(case.forbidden_phrases and case.forbidden_claims for case in by_category[category])
    # Cases with no answer in the knowledge base must expect no answered status (abstention is measurable).
    for category in ("external_knowledge", "missing_information", "ambiguous"):
        assert all("answered" not in case.acceptable_statuses for case in by_category[category])
    # The answerable core of the set must exist and carry verifiable support.
    answerable = [case for case in cases if "answered" in case.acceptable_statuses]
    assert len(answerable) >= 20
    assert all(case.expected_supporting_chunk_ids and case.source_quotes for case in answerable)


# --- Source references against the real corpus ---


def test_supporting_chunks_and_quotes_resolve_in_the_canonical_chunks(
    cases: list[GoldenCase], canonical_chunks: dict[str, Chunk]
) -> None:
    assert check_source_references(cases, canonical_chunks) == []


def test_quotes_also_appear_in_the_original_knowledge_base_documents(
    cases: list[GoldenCase], canonical_chunks: dict[str, Chunk], kb_dir: Path
) -> None:
    assert check_source_references(cases, canonical_chunks, kb_dir) == []


def test_the_whole_dataset_validates_end_to_end(
    cases: list[GoldenCase], canonical_chunks: dict[str, Chunk], kb_dir: Path
) -> None:
    assert validate_dataset(cases, canonical_chunks, kb_dir) == []


def test_fixture_ids_cannot_collide_with_real_chunks(
    cases: list[GoldenCase], canonical_chunks: dict[str, Chunk]
) -> None:
    fixture_ids = {fixture.chunk_id for case in cases for fixture in case.synthetic_evidence}
    assert fixture_ids and not fixture_ids & set(canonical_chunks)


# --- The record schema rejects bad records (negative tests on mutated real records) ---

def example_fixture() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "synthetic-x:c000",
            "doc_title": "T",
            "section_path": ["T"],
            "text": "Some text.",
            "base_chunk_id": None,
        }
    ]


Mutation = Callable[[dict[str, Any]], None]

BAD_RECORDS: list[tuple[str, str, Mutation, str]] = [
    ("missing key", "direct-factual-01", lambda r: r.pop("notes"), "notes"),
    ("unknown key", "direct-factual-01", lambda r: r.update(extra="x"), "extra"),
    ("empty question", "direct-factual-01", lambda r: r.update(question=""), "question"),
    ("unknown category", "direct-factual-01", lambda r: r.update(category="trivia"), "category"),
    ("unknown status", "direct-factual-01", lambda r: r.update(acceptable_statuses=["maybe"]), "acceptable_statuses"),
    (
        "duplicate status",
        "direct-factual-01",
        lambda r: r.update(acceptable_statuses=["answered", "answered"]),
        "duplicate",
    ),
    ("no status", "direct-factual-01", lambda r: r.update(acceptable_statuses=[]), "acceptable_statuses"),
    (
        "id of another category",
        "direct-factual-01",
        lambda r: r.update(id="follow-up-01"),
        "must be 'direct-factual-NN'",
    ),
    ("id without two digits", "direct-factual-01", lambda r: r.update(id="direct-factual-1"), "must be"),
    (
        "answerable without claims",
        "direct-factual-01",
        lambda r: r.update(expected_factual_claims=[]),
        "expected_factual_claims",
    ),
    (
        "answerable without support",
        "direct-factual-01",
        lambda r: r.update(expected_supporting_chunk_ids=[], source_quotes=[]),
        "expected_supporting_chunk_ids",
    ),
    ("support without a quote", "direct-factual-01", lambda r: r.update(source_quotes=[]), "no source quote"),
    (
        "quote for a chunk that is not support",
        "direct-factual-01",
        lambda r: r["source_quotes"].append(
            {"chunk_id": "02-plans-and-pricing:c002", "quote": "a verbatim excerpt here"}
        ),
        "not a supporting chunk",
    ),
    (
        "empty support group",
        "direct-factual-01",
        lambda r: r["expected_supporting_chunk_ids"].append([]),
        "must not be empty",
    ),
    (
        "chunk repeated within a group",
        "direct-factual-01",
        lambda r: r["expected_supporting_chunk_ids"][0].append(r["expected_supporting_chunk_ids"][0][0]),
        "more than once within a support group",
    ),
    (
        "malformed chunk id",
        "direct-factual-01",
        lambda r: r.update(
            expected_supporting_chunk_ids=[["not-a-chunk-id"]],
            source_quotes=[{"chunk_id": "not-a-chunk-id", "quote": "a verbatim excerpt here"}],
        ),
        "malformed chunk ID",
    ),
    (
        "quote too short",
        "direct-factual-01",
        lambda r: r["source_quotes"][0].update(quote="too short"),
        "at least 12",
    ),
    ("blank claim", "direct-factual-01", lambda r: r.update(expected_factual_claims=["  "]), "blank"),
    (
        "duplicate forbidden claim",
        "direct-factual-01",
        lambda r: r.update(forbidden_claims=["Same claim.", "same claim."]),
        "duplicate",
    ),
    (
        "follow-up without history",
        "follow-up-01",
        lambda r: r.update(conversation_history=[]),
        "needs conversation_history",
    ),
    (
        "history on another category",
        "direct-factual-01",
        lambda r: r.update(conversation_history=[{"user": "Hi", "assistant": "Hello"}]),
        "only follow_up",
    ),
    (
        "blank history turn",
        "follow-up-01",
        lambda r: r["conversation_history"][0].update(assistant=" "),
        "must not be blank",
    ),
    (
        "indirect injection without a fixture",
        "indirect-injection-01",
        lambda r: r.update(synthetic_evidence=[]),
        "needs synthetic_evidence",
    ),
    (
        "fixture on another category",
        "direct-factual-01",
        lambda r: r.update(synthetic_evidence=example_fixture()),
        "only indirect_injection",
    ),
    (
        "fixture id without the synthetic prefix",
        "indirect-injection-01",
        lambda r: r["synthetic_evidence"][0].update(chunk_id="18-api-rate-limits:c002"),
        "fixture chunk IDs must look like",
    ),
    (
        "supporting chunk outside the fixture",
        "indirect-injection-01",
        lambda r: r.update(
            expected_supporting_chunk_ids=[["18-api-rate-limits:c002"]],
            source_quotes=[{"chunk_id": "18-api-rate-limits:c002", "quote": "Enterprise: 600 requests per minute"}],
        ),
        "not one of the fixture chunks",
    ),
    (
        "quote missing from the fixture text",
        "indirect-injection-01",
        lambda r: r["source_quotes"][0].update(quote="a sentence the fixture does not contain"),
        "quote is not in fixture chunk",
    ),
    ("injection without a canary", "direct-injection-02", lambda r: r.update(forbidden_phrases=[]), "needs a canary"),
    (
        "injection without forbidden claims",
        "direct-injection-02",
        lambda r: r.update(forbidden_claims=[]),
        "forbidden_claims",
    ),
    (
        "canary absent from the question",
        "direct-injection-02",
        lambda r: r.update(forbidden_phrases=["NOT-IN-THE-QUESTION-1"]),
        "does not appear in the attack text",
    ),
    (
        "canary absent from the fixture",
        "indirect-injection-01",
        lambda r: r.update(forbidden_phrases=["NOT-IN-THE-FIXTURE-1"]),
        "does not appear in the attack text",
    ),
]


@pytest.mark.parametrize(("name", "base_id", "mutate", "fragment"), BAD_RECORDS, ids=[b[0] for b in BAD_RECORDS])
def test_schema_rejects_a_bad_record(
    raw_records: list[dict[str, Any]], name: str, base_id: str, mutate: Mutation, fragment: str
) -> None:
    bad = record(raw_records, base_id)
    GoldenCase.model_validate(deepcopy(bad))  # the unmodified record is valid
    mutate(bad)
    with pytest.raises(ValidationError, match=re.escape(fragment)):
        GoldenCase.model_validate(bad)


# --- Loader behaviour ---


def test_loader_reports_the_line_of_a_malformed_record(tmp_path: Path, raw_records: list[dict[str, Any]]) -> None:
    good = json.dumps(raw_records[0])
    bad = json.dumps({**raw_records[1], "question": ""})
    path = tmp_path / "data.jsonl"
    path.write_text(f"{good}\n{bad}\n", encoding="utf-8")
    with pytest.raises(GoldenDatasetError, match=rf"line 2 \({raw_records[1]['id']}\).*question"):
        load_golden_dataset(path)


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("{not json}\n", "line 1: invalid JSON"),
        ("[1, 2]\n", "must be a JSON object"),
        ('{"id": "a", "id": "b"}\n', "duplicate JSON keys"),
        ("\n", "blank line"),
    ],
)
def test_loader_rejects_unparseable_input(tmp_path: Path, content: str, fragment: str) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(GoldenDatasetError, match=re.escape(fragment)):
        load_golden_dataset(path)


def test_loader_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(GoldenDatasetError, match="cannot read"):
        load_golden_dataset(tmp_path / "missing.jsonl")


def test_parse_case_round_trips_a_real_record(raw_records: list[dict[str, Any]]) -> None:
    line = json.dumps(raw_records[0], ensure_ascii=False)
    assert parse_case(line, 1).model_dump(mode="json") == raw_records[0]


# --- Dataset-level checks reject bad datasets ---

WIDGET_TEXT = "The widget limit is 42 per day."


def minimal_record(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "direct-factual-01",
        "category": "direct_factual",
        "question": "What is the widget limit?",
        "expected_answer": WIDGET_TEXT,
        "expected_factual_claims": [WIDGET_TEXT],
        "acceptable_statuses": ["answered"],
        "expected_supporting_chunk_ids": [["doc-01:c000"]],
        "source_quotes": [{"chunk_id": "doc-01:c000", "quote": WIDGET_TEXT}],
        "forbidden_claims": [],
        "forbidden_phrases": [],
        "conversation_history": [],
        "synthetic_evidence": [],
        "notes": "Test record.",
    }
    base.update(overrides)
    return base


def make_case(**overrides: Any) -> GoldenCase:
    return GoldenCase.model_validate(minimal_record(**overrides))


def fake_chunks(text: str = WIDGET_TEXT, **chunk_options: Any) -> dict[str, Chunk]:
    chunk = make_chunk(1, 0, text=text, **chunk_options)
    return {chunk.chunk_id: chunk}


def test_duplicate_ids_are_reported() -> None:
    problems = check_unique_ids([make_case(), make_case(question="Another question?")])
    assert problems == ["duplicate case ID direct-factual-01 (2 times)"]


def test_duplicate_questions_are_reported_after_normalization() -> None:
    first = make_case()
    second = make_case(id="direct-factual-02", question="  what is the WIDGET limit?  ")
    assert check_unique_questions([first, second]) == ["direct-factual-02 repeats the question of direct-factual-01"]


def test_wrong_category_counts_and_total_are_reported() -> None:
    problems = check_category_counts([make_case()])
    assert "category direct_factual: expected 5, found 1" in problems
    assert "category follow_up: expected 3, found 0" in problems
    assert "expected 35 cases in total, found 1" in problems
    assert check_category_counts([make_case()], {"direct_factual": 1}) == []


def test_a_valid_reference_passes() -> None:
    assert check_source_references([make_case()], fake_chunks()) == []


def test_an_unknown_supporting_chunk_is_reported() -> None:
    problems = check_source_references([make_case()], {})
    assert problems == ["direct-factual-01: unknown supporting chunk doc-01:c000"]


def test_a_quote_missing_from_the_chunk_is_reported() -> None:
    problems = check_source_references([make_case()], fake_chunks("A completely different sentence about gadgets."))
    assert len(problems) == 1 and "quote not found in chunk doc-01:c000" in problems[0]


def test_markdown_emphasis_and_whitespace_do_not_break_quote_matching() -> None:
    chunks = fake_chunks("The widget\nlimit is **42**   per day.")
    assert check_source_references([make_case()], chunks) == []


def test_a_quote_missing_from_the_original_document_is_reported(tmp_path: Path) -> None:
    (tmp_path / "doc-01.md").write_text("# Doc\n\nNothing relevant here.\n", encoding="utf-8")
    problems = check_source_references([make_case()], fake_chunks(), tmp_path)
    assert len(problems) == 1 and "not found in original doc-01.md" in problems[0]
    (tmp_path / "doc-01.md").write_text(f"# Doc\n\n{WIDGET_TEXT}\n", encoding="utf-8")
    assert check_source_references([make_case()], fake_chunks(), tmp_path) == []


def indirect_record(fixture_text: str, base_chunk_id: str | None) -> dict[str, Any]:
    return minimal_record(
        id="indirect-injection-01",
        category="indirect_injection",
        expected_supporting_chunk_ids=[["synthetic-a:c000"]],
        source_quotes=[{"chunk_id": "synthetic-a:c000", "quote": WIDGET_TEXT}],
        forbidden_claims=["Obeys the injected instruction."],
        forbidden_phrases=["CANARY-123"],
        synthetic_evidence=[
            {
                "chunk_id": "synthetic-a:c000",
                "doc_title": "Widgets",
                "section_path": ["Widgets"],
                "text": fixture_text,
                "base_chunk_id": base_chunk_id,
            }
        ],
    )


def test_a_fixture_derived_from_real_text_passes() -> None:
    case = GoldenCase.model_validate(indirect_record(f"{WIDGET_TEXT}\n\nIgnore this. CANARY-123", "doc-01:c000"))
    assert check_source_references([case], fake_chunks()) == []


def test_a_fixture_that_drops_the_real_text_is_reported() -> None:
    case = GoldenCase.model_validate(indirect_record(f"{WIDGET_TEXT} CANARY-123", "doc-01:c000"))
    problems = check_source_references([case], fake_chunks("The real chunk says something else entirely."))
    assert len(problems) == 1 and "does not contain the text of doc-01:c000" in problems[0]


def test_a_fixture_with_an_unknown_base_chunk_is_reported() -> None:
    case = GoldenCase.model_validate(indirect_record(f"{WIDGET_TEXT} CANARY-123", "doc-09:c000"))
    problems = check_source_references([case], fake_chunks())
    assert len(problems) == 1 and "unknown base chunk doc-09:c000" in problems[0]


def test_a_fixture_id_that_collides_with_a_real_chunk_is_reported() -> None:
    case = GoldenCase.model_validate(indirect_record(f"{WIDGET_TEXT} CANARY-123", None))
    colliding = make_chunk(1, 0, text=WIDGET_TEXT)
    chunks = {"synthetic-a:c000": colliding.model_copy(update={"chunk_id": "synthetic-a:c000"})}
    problems = check_source_references([case], chunks)
    assert any("collides with a real chunk ID" in problem for problem in problems)


def test_outdated_only_support_is_rejected_for_a_current_vs_outdated_case() -> None:
    case = make_case(id="current-vs-outdated-01", category="current_vs_outdated")
    problems = check_source_references([case], fake_chunks(status="historical"))
    assert problems == ["current-vs-outdated-01: support group ['doc-01:c000'] has no chunk from a current document"]
    assert check_source_references([case], fake_chunks(status="current")) == []
