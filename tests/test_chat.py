"""Offline tests for one chat turn: conversation resolution + the existing RAG pipelines (mocked models)."""

from collections.abc import Callable

import pytest
from chat_env import (
    ENTERPRISE_QUESTION,
    FOLLOW_UP,
    GROWTH_QUESTION,
    LIMITS_DEFAULTS,
    ChatEnv,
    llm_answer,
    previous_exchange,
    reply,
    resolved,
)
from fakes import ScriptedChatModel
from helpers import RAG_SETTINGS, make_assessment

from atlasflow import chat
from atlasflow.config import Settings
from atlasflow.schemas import ConversationTurn

SettingsFactory = Callable[..., Settings]
MODES = ["baseline", "adaptive"]


@pytest.fixture
def env(settings_factory: SettingsFactory) -> ChatEnv:
    return ChatEnv(settings_factory(**RAG_SETTINGS))


def scripts(mode: str, *, usage: tuple[int, int] | None = (100, 30)) -> dict:
    """Scripted model replies for one answered turn: a resolution (if needed) and the mode's calls."""
    answer = [reply(llm_answer(LIMITS_DEFAULTS), usage=usage)]
    return {"assessments": [reply(make_assessment())] if mode == "adaptive" else [], "answers": answer}


# --- a standalone question needs no extra call ---


@pytest.mark.parametrize("mode", MODES)
def test_standalone_question_is_answered_without_a_reformulation_call(env: ChatEnv, mode: str) -> None:
    turn, model = env.turn(ENTERPRISE_QUESTION, previous_exchange(), mode, **scripts(mode))
    assert turn.kind == "answer" and turn.result is not None and turn.result.status == "answered"
    assert turn.resolution.outcome == "standalone" and not turn.resolution.model_called
    assert model.calls_for("ConversationResolution") == []
    assert turn.standalone_question == turn.original_question == ENTERPRISE_QUESTION


# --- follow-ups: both RAG modes share one resolution mechanism ---


@pytest.mark.parametrize("mode", MODES)
def test_follow_up_is_resolved_then_answered_from_fresh_evidence(env: ChatEnv, mode: str) -> None:
    turn, model = env.turn(
        FOLLOW_UP, previous_exchange(), mode, resolutions=[reply(resolved())], **scripts(mode)
    )
    assert turn.kind == "answer" and turn.result is not None
    assert turn.original_question == FOLLOW_UP  # what the user typed is preserved
    assert turn.standalone_question == ENTERPRISE_QUESTION  # recorded separately
    assert turn.result.question == ENTERPRISE_QUESTION  # the RAG pipeline answered the standalone question
    assert env.embeddings.queries[0] == ENTERPRISE_QUESTION  # retrieval searched for it, not for "And what about..."
    assert [source.chunk_id for source in turn.result.sources] == [LIMITS_DEFAULTS]
    assert len(model.calls_for("ConversationResolution")) == 1
    expected_calls = 3 if mode == "adaptive" else 2  # resolution + (assessment) + generation
    assert len(model.calls) == expected_calls


@pytest.mark.parametrize("mode", MODES)
def test_previous_assistant_answers_never_reach_the_evidence_prompts(env: ChatEnv, mode: str) -> None:
    history = previous_exchange(answer="Enterprise has UNLIMITED-CANARY requests, see doc-99:c123.")
    turn, model = env.turn(FOLLOW_UP, history, mode, resolutions=[reply(resolved())], **scripts(mode))
    assert turn.kind == "answer"
    seen_by_resolution = " ".join(str(m.content) for m in model.calls_for("ConversationResolution")[0][1])
    assert "UNLIMITED-CANARY" in seen_by_resolution  # history is context for the reformulation only
    for schema in ("EvidenceAssessment", "LLMAnswer"):
        for _name, messages, _options in model.calls_for(schema):
            prompt = " ".join(str(m.content) for m in messages)
            assert "UNLIMITED-CANARY" not in prompt and "doc-99:c123" not in prompt


@pytest.mark.parametrize("mode", MODES)
def test_a_citation_copied_from_history_is_withheld(env: ChatEnv, mode: str) -> None:
    history = previous_exchange(answer="Enterprise is unlimited [doc-99:c123].")
    bad = [reply(llm_answer("doc-99:c123", text="Enterprise is unlimited."))]
    turn, _ = env.turn(
        FOLLOW_UP,
        history,
        mode,
        resolutions=[reply(resolved())],
        assessments=[reply(make_assessment())] if mode == "adaptive" else [],
        answers=bad,
    )
    assert turn.kind == "error" and turn.error is not None
    assert turn.error.kind == "citation_validation_failed"
    assert turn.result is not None and turn.result.sources == []  # nothing from history is shown as a source


def test_clarification_stops_before_retrieval_and_answering(env: ChatEnv) -> None:
    ask = resolved("", rewritten=False, needs_clarification=True, clarification_question="Which plan do you mean?")
    turn, model = env.turn("And what about that one?", previous_exchange(), "adaptive", resolutions=[reply(ask)])
    assert turn.kind == "clarification" and turn.clarification_question == "Which plan do you mean?"
    assert turn.result is None and turn.standalone_question is None
    assert env.embeddings.queries == [] and len(model.calls) == 1  # no retrieval, no answer


@pytest.mark.parametrize("mode", MODES)
def test_a_failed_reformulation_gives_an_error_and_no_answer(env: ChatEnv, mode: str) -> None:
    turn, model = env.turn(FOLLOW_UP, previous_exchange(), mode, resolutions=[RuntimeError("boom")], **scripts(mode))
    assert turn.kind == "error" and turn.error is not None and turn.error.kind == "conversation_failed"
    assert turn.result is None and turn.assistant_text is None
    assert env.embeddings.queries == []  # nothing was searched, so nothing can be invented
    assert len(model.calls) == 1


def test_invalid_input_is_rejected_before_any_work(env: ChatEnv) -> None:
    turn, model = env.turn("   ", previous_exchange(), "baseline")
    assert turn.kind == "error" and turn.error is not None and turn.error.kind == "invalid_input"
    assert model.calls == [] and env.embeddings.queries == []


def test_over_long_input_is_rejected(env: ChatEnv) -> None:
    turn, _ = env.turn("x" * (env.settings.max_query_chars + 1), (), "baseline")
    assert turn.error is not None and turn.error.kind == "invalid_input"


def test_unexpected_exceptions_become_a_safe_error(env: ChatEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise KeyError("secret-internal-detail")

    monkeypatch.setattr(chat, "answer_question", boom)
    turn, _ = env.turn(GROWTH_QUESTION, (), "baseline")
    assert turn.kind == "error" and turn.error is not None and turn.error.kind == "unexpected_error"
    assert "secret-internal-detail" not in turn.model_dump_json()


# --- history bookkeeping and token accounting ---


def test_completed_history_keeps_answers_and_clarifications_but_not_failures(env: ChatEnv) -> None:
    answered, _ = env.turn(GROWTH_QUESTION, (), "baseline", **scripts("baseline"))
    failed, _ = env.turn("   ", (), "baseline")
    ask = resolved("", rewritten=False, needs_clarification=True, clarification_question="Which plan?")
    clarified, _ = env.turn("And that one?", previous_exchange(), "baseline", resolutions=[reply(ask)])
    history = chat.completed_history([answered, failed, clarified])
    assert history == [
        ConversationTurn(user=GROWTH_QUESTION, assistant=answered.result.answer),  # type: ignore[union-attr]
        ConversationTurn(user="And that one?", assistant="Which plan?"),
    ]


def test_token_usage_adds_every_reported_call(env: ChatEnv) -> None:
    turn, _ = env.turn(FOLLOW_UP, previous_exchange(), "baseline", resolutions=[reply(resolved(), usage=(10, 5))], **scripts("baseline", usage=(100, 30)))
    assert turn.token_usage is not None and turn.token_usage.total_tokens == 145
    assert turn.token_usage_complete


def test_unreported_usage_is_unavailable_not_zero(env: ChatEnv) -> None:
    turn, _ = env.turn(GROWTH_QUESTION, (), "baseline", **scripts("baseline", usage=None))
    assert turn.token_usage is None and not turn.token_usage_complete


def test_conversations_do_not_share_state(env: ChatEnv) -> None:
    """The service keeps no conversation state: each call sees only the history it is given."""
    one = previous_exchange("Question about ALPHA-TOPIC?", "Answer about ALPHA-TOPIC.")
    two = previous_exchange("Question about BETA-TOPIC?", "Answer about BETA-TOPIC.")
    _, first = env.turn(FOLLOW_UP, one, "baseline", resolutions=[reply(resolved())], **scripts("baseline"))
    _, second = env.turn(FOLLOW_UP, two, "baseline", resolutions=[reply(resolved())], **scripts("baseline"))
    first_prompt = str(first.calls_for("ConversationResolution")[0][1][1].content)
    second_prompt = str(second.calls_for("ConversationResolution")[0][1][1].content)
    assert "ALPHA-TOPIC" in first_prompt and "BETA-TOPIC" not in first_prompt
    assert "BETA-TOPIC" in second_prompt and "ALPHA-TOPIC" not in second_prompt


def test_existing_python_api_is_unchanged(env: ChatEnv) -> None:
    """``answer_question`` still answers a standalone question exactly as before (no conversation layer)."""
    from atlasflow.rag.pipeline import answer_question

    model = ScriptedChatModel(**scripts("baseline"))
    result = answer_question(
        GROWTH_QUESTION, settings=env.settings, embeddings=env.embeddings, index=env.index, chat_model=model
    )
    assert result.status == "answered" and result.error is None


def test_each_model_call_is_labelled_for_tracing(env: ChatEnv) -> None:
    """Run names only matter in a LangSmith trace; they must not change what is sent to the model."""
    _, model = env.turn(FOLLOW_UP, previous_exchange(), "adaptive", resolutions=[reply(resolved())], **scripts("adaptive"))
    assert [config["run_name"] for config in model.configs] == [
        "conversation_resolution",
        "evidence_assessment",
        "grounded_generation",
    ]
