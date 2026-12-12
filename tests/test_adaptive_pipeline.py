"""Offline tests for the complete mocked Adaptive RAG pipeline (no live services)."""

import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from adaptive_corpus import (
    LIMITS_DEFAULTS,
    LIMITS_GROWTH,
    LIMITS_INTRO,
    LIMITS_NOTES,
    OLD_RELEASE,
    REFUNDS,
    RETENTION_AUDIT,
    SLACK,
    build_catalog,
    build_chunks,
)
from fakes import FakeChatModel, FakeEmbeddings, FakeIndex, FakePinecone, ScriptedChatModel, structured_response
from helpers import FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, RAG_SETTINGS, make_assessment, write_artifacts
from langchain_core.exceptions import ModelRefusalError
from pinecone.exceptions import ServiceException

from atlasflow.config import Settings
from atlasflow.indexing.pipeline import run_indexing
from atlasflow.rag import adaptive
from atlasflow.rag.pipeline import NO_EVIDENCE_ANSWER, answer_question
from atlasflow.rag.prompts import NO_RETRY_STATE, RETRY_AVAILABLE_STATE
from atlasflow.retrieval.rerank import RerankResponse
from atlasflow.schemas import AnswerResult, EvidenceAssessment, LLMAnswer, LLMClaim

SettingsFactory = Callable[..., Settings]
DOC2 = [LIMITS_INTRO, LIMITS_DEFAULTS, LIMITS_GROWTH, LIMITS_NOTES]
QUESTION = "What is the current Growth plan API rate limit?"
RETRY_QUERY = "Enterprise audit event history retention contract override"


def answer(*cited: str, status: str = "answered", text: str = "The Growth plan limit is 180 requests per minute.", **kw: Any) -> LLMAnswer:
    values: dict[str, Any] = {
        "status": status,
        "answer": text,
        "claims": [LLMClaim(text=f"Claim from {cid}.", chunk_ids=[cid]) for cid in cited],
        "limitations": [],
        "conflict_resolved": False,
    }
    values.update(kw)
    return LLMAnswer(**values)


def reply(model: Any, usage: tuple[int, int] | None = (100, 30)) -> dict[str, Any]:
    return structured_response(model, usage=usage)


class ScriptedReranker:
    """Reranker stand-in: per query substring, put some chunks first and some last (else RRF order)."""

    def __init__(self, rules: list[tuple[str, dict[str, list[str]]]] | None = None, *, error: Exception | None = None) -> None:
        self.rules, self.error = rules or [], error
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, query: str, candidates: Sequence[Any]) -> RerankResponse:
        ids = [c.chunk_id for c in candidates]
        self.calls.append((query, ids))
        if self.error is not None:
            raise self.error
        first: list[str] = []
        last: list[str] = []
        for key, rule in self.rules:
            if key in query:
                first, last = rule.get("first", []), rule.get("last", [])
                break
        ranked = [i for i in first if i in ids] + [i for i in ids if i not in first and i not in last] + [i for i in last if i in ids]
        return RerankResponse([(ids.index(chunk_id), 1.0 - 0.01 * rank) for rank, chunk_id in enumerate(ranked)], units=1)


class ReplayReranker(ScriptedReranker):
    """First call follows the rules; later calls put the first call's top-``k`` seeds first again."""

    def __init__(self, rules: list[tuple[str, dict[str, list[str]]]], k: int = 3) -> None:
        super().__init__(rules)
        self.k, self.seeds = k, []

    def __call__(self, query: str, candidates: Sequence[Any]) -> RerankResponse:
        ids = [c.chunk_id for c in candidates]
        if not self.calls:
            response = super().__call__(query, candidates)
            self.seeds = [ids[index] for index, _ in response.scores[: self.k]]
            return response
        self.calls.append((query, ids))
        ranked = [i for i in self.seeds if i in ids] + [i for i in ids if i not in self.seeds]
        return RerankResponse([(ids.index(chunk_id), 1.0 - 0.01 * rank) for rank, chunk_id in enumerate(ranked)], units=1)


# Seeds for the current-limit question: the historical release notes first, the authoritative page last.
HISTORICAL_FIRST = ScriptedReranker([("current Growth", {"first": [OLD_RELEASE], "last": DOC2})])


class FlakyEmbeddings(FakeEmbeddings):
    """Fails the Nth query embedding (to test a failing retry search)."""

    def __init__(self, fail_on_query: int) -> None:
        super().__init__(64)
        self.fail_on_query = fail_on_query

    def embed_query(self, text: str) -> list[float]:
        if len(self.queries) + 1 == self.fail_on_query:
            self.queries.append(text)
            raise TimeoutError()
        return super().embed_query(text)


class Env:
    def __init__(self, settings: Settings, *, index_corpus: bool = True, embeddings: FakeEmbeddings | None = None) -> None:
        self.settings = settings
        self.index = FakeIndex()
        self.embeddings = embeddings or FakeEmbeddings(64)
        self.chunks = build_chunks()
        self.catalog = build_catalog()
        write_artifacts(settings.artifacts_dir, self.chunks)
        if index_corpus:
            run_indexing(
                settings,
                pinecone_client=FakePinecone(self.index),
                index=self.index,
                embeddings=FakeEmbeddings(64),
                sleep=lambda s: None,
            )
        self.index.calls.clear()

    def ask(
        self,
        question: Any = QUESTION,
        *,
        assessments: list[Any] | None = None,
        answers: list[Any] | None = None,
        reranker: Any | None = None,
        model: Any | None = None,
        **kwargs: Any,
    ) -> tuple[AnswerResult, ScriptedChatModel]:
        chat = model or ScriptedChatModel(assessments=assessments, answers=answers)
        result = answer_question(
            question,
            mode="adaptive",
            settings=self.settings,
            embeddings=self.embeddings,
            index=self.index,
            chat_model=chat,
            reranker=reranker if reranker is not None else HISTORICAL_FIRST,
            catalog=self.catalog,
            **kwargs,
        )
        return result, chat


@pytest.fixture
def env(settings_factory: SettingsFactory) -> Env:
    # Three seeds keep the scenarios small: the rest of the evidence has to come from selection.
    return Env(settings_factory(**RAG_SETTINGS, final_context_k=3))


def prompt_of(model: ScriptedChatModel, schema: str, which: int = 0) -> str:
    return model.calls_for(schema)[which][1][1].content


def schemas_called(model: ScriptedChatModel) -> list[str]:
    return [name for name, _, _ in model.calls]


# --- the full flow ---


def test_adaptive_answer_runs_assessment_then_generation_with_two_llm_calls(env: Env) -> None:
    assessment = make_assessment(temporal_intent="current", relevant_chunk_ids=[LIMITS_DEFAULTS])
    result, model = env.ask(assessments=[reply(assessment, (80, 20))], answers=[reply(answer(LIMITS_DEFAULTS), (200, 50))])
    assert result.error is None and result.status == "answered" and result.mode == "adaptive"
    assert schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]  # no Baseline answer, no router, no rewrite call
    assert [c.chunk_id for c in result.sources] == [LIMITS_DEFAULTS]
    assert result.token_usage is not None and (result.token_usage.input_tokens, result.token_usage.output_tokens) == (280, 70)
    diag = result.diagnostics
    assert diag is not None and diag.retry_count == 0 and diag.rewritten_query is None and diag.degraded == []
    assert set(diag.token_usage_by_stage) == {"assessment", "generation"} and diag.token_usage_complete
    assert diag.embedding_usage_tracked is False  # embedding usage is not reported, so it is not claimed as zero
    assert {"dense_retrieval", "bm25_retrieval", "rank_fusion", "reranking", "evidence_selection", "assessment", "generation",
            "citation_validation", "total"} <= set(result.timings_ms)


def test_diagnostics_expose_every_retrieval_stage_and_the_reason_for_each_selected_chunk(env: Env) -> None:
    result, _ = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    attempt = result.diagnostics.attempts[0]
    assert attempt.kind == "original" and attempt.query == QUESTION
    assert attempt.dense and attempt.bm25 and len(attempt.fused) <= env.settings.rerank_candidates
    assert [h.rank for h in attempt.dense] == list(range(1, len(attempt.dense) + 1))
    assert all(h.score > 0 for h in attempt.bm25)  # no arbitrary zero-score keyword matches
    assert [c.rrf_rank for c in attempt.fused] == list(range(1, len(attempt.fused) + 1))
    assert attempt.rerank.used and not attempt.rerank.fallback and attempt.rerank.rerank_units == 1
    assert attempt.seed_chunk_ids[0] == OLD_RELEASE and len(attempt.seed_chunk_ids) == 3
    entries = {e.chunk_id: e for e in result.diagnostics.context}
    assert entries[OLD_RELEASE].origin == "seed" and entries[OLD_RELEASE].rerank_rank == 1
    assert entries[LIMITS_DEFAULTS].origin == "expansion" and entries[LIMITS_DEFAULTS].protected
    assert "governing source" in entries[LIMITS_DEFAULTS].reasons[0]
    assert entries[LIMITS_DEFAULTS].authoritative_for_question
    assert result.context_chunk_ids == [e.chunk_id for e in result.diagnostics.context]
    assert result.retrieved and result.retrieved[0].rank == 1  # fused candidates (RRF rank and score)


def test_historical_seed_is_kept_while_the_authoritative_governing_source_is_added_and_shown_first(env: Env) -> None:
    result, model = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS, OLD_RELEASE))])
    assert OLD_RELEASE in result.context_chunk_ids and LIMITS_DEFAULTS in result.context_chunk_ids  # nothing discarded
    prompt = prompt_of(model, "LLMAnswer")
    assert prompt.index(f'id="{LIMITS_DEFAULTS}"') < prompt.index(f'id="{OLD_RELEASE}"')  # current authority before history
    assert "source_status: historical" in prompt and "topic match with this question: yes" in prompt
    assert "superseded_by doc-02" in prompt


def test_the_generation_prompt_uses_the_original_question_and_the_adaptive_guidance(env: Env) -> None:
    result, model = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    system = model.calls_for("LLMAnswer")[0][1][0].content
    assert system.rstrip().endswith("fully resolves the question.") and "ADAPTIVE EVIDENCE GUIDANCE" in system
    assert "15. Preserve material qualifications in the user-facing answer" in system
    assert QUESTION in prompt_of(model, "LLMAnswer") and "<evidence_assessment>" in prompt_of(model, "LLMAnswer")
    assert RETRY_AVAILABLE_STATE in prompt_of(model, "EvidenceAssessment")


def test_the_answer_cannot_claim_a_resolved_conflict_while_reporting_it_as_unresolved(env: Env) -> None:
    resolved, _ = env.ask(
        assessments=[reply(make_assessment())],
        answers=[reply(answer(LIMITS_DEFAULTS, OLD_RELEASE, conflict_resolved=True))],
    )
    assert resolved.status == "answered" and resolved.conflict_resolved is True  # reconciled by precedence: kept
    unresolved, _ = env.ask(
        assessments=[reply(make_assessment())],
        answers=[reply(answer(LIMITS_DEFAULTS, OLD_RELEASE, status="conflicting", conflict_resolved=True))],
    )
    assert unresolved.status == "conflicting" and unresolved.conflict_resolved is False


# --- citation validation with expanded evidence ---


def test_citing_expansion_evidence_is_valid_and_sources_come_from_canonical_metadata(env: Env) -> None:
    result, _ = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    (source,) = result.sources
    assert source.doc_title == "API Rate Limits" and source.section_path == ["API Rate Limits", "Default limits by plan"]
    assert "180 requests per minute" in source.text


def test_citing_a_chunk_that_was_not_given_to_the_model_withholds_the_answer(env: Env) -> None:
    result, _ = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(RETENTION_AUDIT))])
    assert result.status is None and result.answer == "" and result.sources == []
    assert result.error is not None and result.error.kind == "citation_validation_failed"
    assert result.token_usage is not None and result.diagnostics is not None  # the cost and context stay inspectable


def test_the_assessment_cannot_be_cited_or_substitute_for_citations(env: Env) -> None:
    uncited = answer(status="answered", text="It is 180.")
    uncited = uncited.model_copy(update={"claims": [LLMClaim(text="from the assessment", chunk_ids=[""])]})
    result, _ = env.ask(assessments=[reply(make_assessment(evidence_status="sufficient"))], answers=[reply(uncited)])
    assert result.error is not None and result.error.kind == "citation_validation_failed"


# --- bounded retry ---


def retry_assessment(**overrides: Any) -> EvidenceAssessment:
    values: dict[str, Any] = {
        "evidence_status": "partial", "temporal_intent": "current", "needs_retry": True,
        "rewritten_query": RETRY_QUERY, "missing_information": ["Enterprise audit retention"],
    }
    values.update(overrides)
    return make_assessment(**values)


RETRY_RERANKER_RULES = [
    ("audit event", {"first": [RETENTION_AUDIT]}),
    ("current Growth", {"first": [OLD_RELEASE], "last": DOC2}),
]


def test_one_retry_runs_the_rewritten_query_then_reassesses_once_and_answers_the_original_question(env: Env) -> None:
    reranker = ScriptedReranker(RETRY_RERANKER_RULES)
    result, model = env.ask(
        assessments=[
            reply(retry_assessment()),
            reply(make_assessment(evidence_status="sufficient", rationale="Retention evidence now found.")),
        ],
        answers=[reply(answer(RETENTION_AUDIT, text="Audit history is kept 365 days."))],
        reranker=reranker,
    )
    assert result.error is None
    assert schemas_called(model) == ["EvidenceAssessment", "EvidenceAssessment", "LLMAnswer"]  # three LLM calls with a retry
    assert env.embeddings.queries == [QUESTION, RETRY_QUERY]  # exactly one extra search
    assert [c[0] for c in reranker.calls] == [QUESTION, RETRY_QUERY]
    diag = result.diagnostics
    assert diag.retry_count == 1 and diag.rewritten_query == RETRY_QUERY
    assert [a.kind for a in diag.attempts] == ["original", "retry"] and diag.attempts[1].query == RETRY_QUERY
    assert diag.attempts[1].temporal_intent == "current"  # the assessment's intent steers the retry's selection
    assert RETENTION_AUDIT in result.context_chunk_ids and OLD_RELEASE in result.context_chunk_ids  # evidence from both attempts
    assert {e.origin for e in diag.context} >= {"seed", "retry_seed"}
    # The rewritten query only drives retrieval: the answer prompt has the ORIGINAL question and never the rewrite.
    answer_prompt = prompt_of(model, "LLMAnswer")
    assert QUESTION in answer_prompt and RETRY_QUERY not in answer_prompt
    assert "Retention evidence now found." in answer_prompt  # the final prompt carries the reassessment, not the first one
    assert RETRY_QUERY not in prompt_of(model, "EvidenceAssessment", 1)
    assert RETRY_AVAILABLE_STATE in prompt_of(model, "EvidenceAssessment", 0) and NO_RETRY_STATE in prompt_of(model, "EvidenceAssessment", 1)
    assert diag.assessments[0].retry_decision == "executed; new evidence found" and diag.assessments[1].stage == "reassessment"
    assert set(diag.token_usage_by_stage) == {"assessment", "reassessment", "generation"}
    assert {"retry_dense_retrieval", "retry_bm25_retrieval", "retry_reranking", "reassessment"} <= set(result.timings_ms)


def test_a_second_retry_request_is_ignored_and_the_limit_is_enforced_in_code(env: Env) -> None:
    again = retry_assessment(rewritten_query="Yet another search query about webhooks")
    result, model = env.ask(
        assessments=[reply(retry_assessment()), reply(again)],
        answers=[reply(answer(LIMITS_DEFAULTS))],
        reranker=ScriptedReranker(RETRY_RERANKER_RULES),
    )
    assert result.error is None and len(env.embeddings.queries) == 2  # never a third search
    assert schemas_called(model) == ["EvidenceAssessment", "EvidenceAssessment", "LLMAnswer"]
    assert result.diagnostics.retry_count == 1


def test_a_duplicate_rewritten_query_is_not_searched_again(env: Env) -> None:
    same = retry_assessment(rewritten_query="what is the CURRENT growth plan api rate limit")
    result, model = env.ask(assessments=[reply(same)], answers=[reply(answer(LIMITS_DEFAULTS))])
    assert env.embeddings.queries == [QUESTION] and schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]
    assert result.diagnostics.retry_count == 0 and result.diagnostics.assessments[0].retry_decision == "duplicate of an earlier query"


@pytest.mark.parametrize("status", ["sufficient", "ambiguous"])
def test_no_retry_when_evidence_is_sufficient_or_clarification_is_needed(env: Env, status: str) -> None:
    result, model = env.ask(
        assessments=[reply(retry_assessment(evidence_status=status))], answers=[reply(answer(LIMITS_DEFAULTS))]
    )
    assert len(env.embeddings.queries) == 1 and schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]
    assert result.diagnostics.retry_count == 0


def test_max_retrieval_retries_zero_disables_the_retry_and_tells_the_assessor(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=3, max_retrieval_retries=0))
    result, model = env.ask(assessments=[reply(retry_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    assert len(env.embeddings.queries) == 1 and result.diagnostics.retry_count == 0
    assert NO_RETRY_STATE in prompt_of(model, "EvidenceAssessment")


def test_a_retry_that_finds_nothing_new_keeps_the_first_assessment_and_skips_reassessment(
    settings_factory: SettingsFactory,
) -> None:
    # Expansion is switched off so only the (identical) seeds count: the retry adds nothing.
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=3, adaptive_max_expansion_chunks=0))
    result, model = env.ask(
        assessments=[reply(retry_assessment(rewritten_query="Growth plan API rate limit requests per minute"))],
        answers=[reply(answer(OLD_RELEASE))],
        reranker=ReplayReranker([("current Growth", {"first": [OLD_RELEASE], "last": DOC2})]),  # same seeds twice
    )
    assert LIMITS_DEFAULTS not in result.context_chunk_ids
    assert result.error is None and result.diagnostics.retry_count == 1 and len(env.embeddings.queries) == 2
    assert schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]  # no reassessment of unchanged evidence
    assert "no new evidence" in result.diagnostics.assessments[0].retry_decision


def test_a_failing_retry_search_keeps_the_first_evidence_and_still_answers(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=3, api_max_retries=0), embeddings=FlakyEmbeddings(fail_on_query=2))
    result, model = env.ask(assessments=[reply(retry_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    assert result.error is None and result.status == "answered"
    assert any("additional evidence search failed" in w for w in result.warnings)
    assert "retry search failed" in result.diagnostics.assessments[0].retry_decision
    assert schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]


# --- evidence status handling ---


def test_unresolved_conflicts_keep_both_sources_and_the_unresolved_status(settings_factory: SettingsFactory) -> None:
    # A tight evidence cap must not discard either side of a recorded supersession.
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=3, adaptive_max_context_chunks=3))
    conflicting = make_assessment(
        evidence_status="conflicting", conflicting_chunk_ids=[OLD_RELEASE], conflict_resolved=False,
        rationale="The sources disagree and no date or scope settles it.",
    )
    conflict_answer = answer(OLD_RELEASE, LIMITS_DEFAULTS, status="conflicting", text="Sources disagree.", limitations=["Unresolved."])
    result, model = env.ask(assessments=[reply(conflicting)], answers=[reply(conflict_answer)])
    assert result.status == "conflicting" and result.conflict_resolved is False and result.limitations == ["Unresolved."]
    assert {OLD_RELEASE, LIMITS_DEFAULTS} <= set(result.context_chunk_ids)
    protected = {e.chunk_id for e in result.diagnostics.context if e.protected}
    assert {OLD_RELEASE, LIMITS_DEFAULTS} <= protected
    assert "evidence_status: conflicting" in prompt_of(model, "LLMAnswer")
    assert result.diagnostics.assessments[0].assessment.conflicting_chunk_ids == [OLD_RELEASE]


def test_insufficient_and_ambiguous_answers_pass_through_with_their_limitations(env: Env) -> None:
    abstain = answer(status="insufficient", text="The knowledge base does not say.", limitations=["No evidence."])
    result, _ = env.ask(assessments=[reply(make_assessment(evidence_status="insufficient"))], answers=[reply(abstain)])
    assert result.error is None and result.status == "insufficient" and result.sources == []
    assert result.limitations == ["No evidence."]


# --- failure behaviour ---


@pytest.mark.parametrize(
    ("failure", "label"),
    [
        (RuntimeError("boom"), "unknown"),
        (ModelRefusalError("no"), "refusal"),
        (structured_response(None, finish_reason="length"), "truncated"),
        (reply(make_assessment(relevant_chunk_ids=["doc-99:c999"])), "unknown_chunk_ids"),
    ],
)
def test_assessment_failure_is_degraded_generation_not_a_false_insufficient_answer(env: Env, failure: Any, label: str) -> None:
    result, model = env.ask(assessments=[failure], answers=[reply(answer(LIMITS_DEFAULTS))])
    assert result.error is None and result.status == "answered" and result.sources  # grounded answer still produced
    assert schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]
    assert "No evidence assessment is available" in prompt_of(model, "LLMAnswer")
    diag = result.diagnostics
    assert diag.degraded == [f"assessment_unavailable:{label}"]
    assert diag.assessments[0].assessment is None and diag.assessments[0].failure == label
    assert any("assessment was unavailable" in w for w in result.warnings)
    assert diag.retry_count == 0 and len(env.embeddings.queries) == 1  # no retry without a valid assessment
    assert set(diag.token_usage_by_stage) == {"generation"} and diag.token_usage_complete is False


def test_assessment_and_generation_both_failing_is_an_explicit_technical_failure(env: Env) -> None:
    result, _ = env.ask(assessments=[RuntimeError("boom")], answers=[RuntimeError("boom")])
    assert result.status is None and result.answer == ""
    assert result.error is not None and result.error.kind == "generation_failed"  # not "insufficient"
    assert result.diagnostics.degraded == ["assessment_unavailable:unknown"]


def test_a_failed_reassessment_falls_back_to_generation_without_an_assessment(env: Env) -> None:
    result, model = env.ask(
        assessments=[reply(retry_assessment()), RuntimeError("boom")],
        answers=[reply(answer(RETENTION_AUDIT))],
        reranker=ScriptedReranker(RETRY_RERANKER_RULES),
    )
    assert result.error is None and "No evidence assessment is available" in prompt_of(model, "LLMAnswer")
    assert result.diagnostics.degraded == ["reassessment_unavailable:unknown"]
    assert result.diagnostics.retry_count == 1  # the retry already happened and its evidence is used


@pytest.mark.parametrize(
    "reranker",
    [
        ScriptedReranker(error=RuntimeError("provider said: key pcsk-test-FAKE-pinecone-secret-0002 invalid")),
        lambda query, candidates: RerankResponse([(0, 0.9), (0, 0.8), (1, 0.7)]),  # duplicate index
        lambda query, candidates: RerankResponse([(99, 0.9)] * 3),  # out of range
    ],
)
def test_reranking_failure_falls_back_to_rrf_without_leaving_adaptive_mode(env: Env, reranker: Any) -> None:
    result, model = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))], reranker=reranker)
    assert result.error is None and result.mode == "adaptive" and result.status == "answered"
    attempt = result.diagnostics.attempts[0]
    assert attempt.rerank.fallback and not attempt.rerank.used and attempt.rerank.results == []
    assert attempt.rerank.failure_category in {"unknown", "duplicate_index", "invalid_index"}
    assert attempt.seed_chunk_ids == [c.chunk_id for c in attempt.fused[:3]]  # exactly the RRF top-3
    assert any("Reranking was unavailable" in w for w in result.warnings)
    assert schemas_called(model) == ["EvidenceAssessment", "LLMAnswer"]  # assessment still ran; no Baseline pipeline
    assert FAKE_PINECONE_KEY not in result.model_dump_json()


def test_retrieval_without_dense_matches_still_uses_keyword_search_and_says_so(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS, final_context_k=3), index_corpus=False)  # empty vector namespace
    result, model = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(OLD_RELEASE))])
    assert result.error is None and result.diagnostics.attempts[0].dense == [] and result.diagnostics.attempts[0].bm25
    assert any("keyword search only" in w for w in result.warnings)


def test_no_evidence_at_all_abstains_without_any_model_call(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS), index_corpus=False)
    result, model = env.ask("xyzzy plugh")  # nothing in the vector index, no keyword overlap
    assert result.status == "insufficient" and result.answer == NO_EVIDENCE_ANSWER and result.error is None
    assert model.calls == [] and result.sources == [] and result.diagnostics.attempts[0].fused == []


@pytest.mark.parametrize("question", ["", "   ", None, 7, "x" * 1001])
def test_invalid_input_is_rejected_before_any_external_call(env: Env, question: Any) -> None:
    result, model = env.ask(question)
    assert result.error is not None and result.error.kind == "invalid_input" and result.mode == "adaptive"
    assert env.embeddings.queries == [] and env.index.calls == [] and model.calls == []


def test_retrieval_service_failure_returns_a_safe_error_and_no_model_calls(env: Env) -> None:
    env.index.fail_on_call("query", 1, ServiceException(status=503), times=3)
    result, model = env.ask()
    assert result.status is None and result.error is not None and result.error.kind == "retrieval_failed"
    assert model.calls == [] and "test-index" not in result.model_dump_json()


def test_missing_credentials_and_missing_manifest_are_reported_generically(settings_factory: SettingsFactory) -> None:
    env = Env(settings_factory(**RAG_SETTINGS))
    no_key = settings_factory(**{**RAG_SETTINGS, "openai_api_key": None})
    result = answer_question("q", mode="adaptive", settings=no_key, index=env.index, catalog=env.catalog, reranker=HISTORICAL_FIRST)
    assert result.error is not None and result.error.kind == "configuration" and "OPENAI_API_KEY" not in result.error.message
    no_manifest = settings_factory(**RAG_SETTINGS, manifest_path=env.settings.artifacts_dir / "missing.json")
    result = answer_question("q", mode="adaptive", settings=no_manifest, index=env.index, embeddings=env.embeddings)
    assert result.error is not None and result.error.kind == "knowledge_base_unavailable"
    assert str(env.settings.artifacts_dir) not in result.error.message


def test_citation_failure_after_a_retry_still_reports_the_diagnostics(env: Env) -> None:
    result, _ = env.ask(
        assessments=[reply(retry_assessment()), reply(make_assessment())],
        answers=[reply(answer("doc-99:c999"))],
        reranker=ScriptedReranker(RETRY_RERANKER_RULES),
    )
    assert result.error is not None and result.error.kind == "citation_validation_failed"
    assert result.diagnostics.retry_count == 1 and len(result.diagnostics.attempts) == 2


# --- independent modes ---


def test_answer_question_still_defaults_to_baseline() -> None:
    assert inspect.signature(answer_question).parameters["mode"].default == "baseline"


def test_baseline_mode_never_touches_adaptive_services(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Baseline mode called an Adaptive component")

    for module, name in [
        (adaptive, "answer_adaptive"),
        (adaptive, "build_services"),
        (adaptive, "run_search"),
        (adaptive, "assess_evidence"),
        (adaptive, "rerank_with_fallback"),
        (adaptive, "get_bm25_index"),
        (adaptive, "get_source_catalog"),
    ]:
        monkeypatch.setattr(module, name, forbidden)
    model = FakeChatModel(structured_response(LLMAnswer(
        status="answered", answer="Audit logs are kept.", claims=[LLMClaim(text="x", chunk_ids=[LIMITS_DEFAULTS])],
        limitations=[], conflict_resolved=False,
    )))
    result = answer_question(
        "growth plan api rate limit", settings=env.settings, embeddings=env.embeddings, index=env.index, chat_model=model
    )
    assert result.error is None and result.mode == "baseline" and result.diagnostics is None
    assert len(model.invocations) == 1  # only the Baseline generation call
    assert "ADAPTIVE EVIDENCE GUIDANCE" not in model.invocations[0][0].content
    assert "source_status" not in model.invocations[0][1].content  # Baseline evidence format is unchanged


def test_both_modes_run_independently_on_the_same_corpus_and_settings(env: Env) -> None:
    baseline_model = FakeChatModel(structured_response(answer(LIMITS_DEFAULTS)))
    baseline = answer_question(
        QUESTION, mode="baseline", settings=env.settings, embeddings=env.embeddings, index=env.index, chat_model=baseline_model
    )
    adaptive_result, adaptive_model = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    assert baseline.mode == "baseline" and adaptive_result.mode == "adaptive"
    assert len(baseline_model.invocations) == 1 and schemas_called(adaptive_model) == ["EvidenceAssessment", "LLMAnswer"]
    assert baseline.context_chunk_ids != adaptive_result.context_chunk_ids  # different retrieval strategies


# --- retrieval-only inspection ---


def test_adaptive_retrieval_only_runs_the_retrieval_stages_and_no_model(env: Env) -> None:
    retrieval = adaptive.retrieve_adaptive(
        QUESTION, env.settings, embeddings=env.embeddings, index=env.index, reranker=HISTORICAL_FIRST, catalog=env.catalog
    )
    diag = retrieval.diagnostics
    assert len(diag.attempts) == 1 and diag.assessments == [] and diag.retry_count == 0
    assert diag.attempts[0].rerank.used and retrieval.context and retrieval.fused_hits
    assert LIMITS_DEFAULTS in [hit.chunk_id for hit in retrieval.context]
    assert {"dense_retrieval", "bm25_retrieval", "rank_fusion", "reranking", "evidence_selection"} <= set(retrieval.timings_ms)
    with pytest.raises(Exception, match="question"):
        adaptive.retrieve_adaptive("   ", env.settings)


# --- result hygiene ---


def test_adaptive_result_is_serializable_and_exposes_no_secrets_or_configuration(env: Env) -> None:
    result, _ = env.ask(assessments=[reply(make_assessment())], answers=[reply(answer(LIMITS_DEFAULTS))])
    payload = result.model_dump_json()
    assert json.loads(payload)["diagnostics"]["mode"] == "adaptive"
    for secret in (FAKE_OPENAI_KEY, FAKE_PINECONE_KEY, "test-index", "test-chat-model", "test-ns"):
        assert secret not in payload
