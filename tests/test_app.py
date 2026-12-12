"""Streamlit AppTest tests for ``app.py`` with the chat service mocked (no model, no network).

The service double records every call, so these tests can prove that reruns, sidebar changes and feedback
never regenerate an answer, that the follow-up history is bounded to completed exchanges, and that
sessions do not share state.
"""

from pathlib import Path
from typing import Any

import pytest
from chat_env import GROWTH_QUESTION, make_turn
from helpers import FAKE_OPENAI_KEY, make_chunks, write_artifacts
from streamlit.testing.v1 import AppTest

from atlasflow import chat
from atlasflow.config import PROJECT_ROOT, get_settings
from atlasflow.schemas import ConversationTurn, PipelineError

APP = str(PROJECT_ROOT / "app.py")
QUESTION = "What is the current API rate limit for the Growth plan?"
ANSWER = "The Growth plan limit is 180 requests per minute."


class Service:
    """Stands in for ``chat.answer_turn``: records calls, returns queued turns (else a default answer)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[ConversationTurn], str]] = []
        self.queue: list[Any] = []

    def __call__(self, question: str, history: Any, mode: str, **kwargs: Any) -> Any:
        self.calls.append((question, list(history), mode))
        return self.queue.pop(0) if self.queue else make_turn(question, mode=mode, answer=ANSWER)


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Service:
    write_artifacts(tmp_path / "artifacts", make_chunks(3))
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    fake = Service()
    monkeypatch.setattr(chat, "answer_turn", fake)
    return fake


def new_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30)


def ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def button(at: AppTest, label: str) -> Any:
    return next(b for b in at.button if b.label == label)


def page_text(at: AppTest) -> str:
    elements = [*at.markdown, *at.caption, *at.error, *at.warning, *at.code, *at.expander, *at.title, *at.header]
    return "\n".join(str(getattr(e, "value", None) or getattr(e, "label", "")) for e in elements)


# --- start-up and layout ---


def test_app_starts_with_the_expected_controls(service: Service) -> None:
    at = new_app().run()
    assert not at.exception
    assert at.title[0].value == "AtlasFlow Knowledge Assistant"
    assert at.radio[0].label == "RAG mode" and at.radio[0].value == "baseline"  # the Settings default
    assert at.radio[0].options == ["Adaptive RAG", "Baseline RAG"]
    assert len(at.sidebar.button) == 5  # four examples + clear
    assert len(at.chat_input) == 1 and not at.chat_message
    assert any("Knowledge base: 1 document, 3 sections." in c.value for c in at.caption)
    assert any("LangSmith tracing: off." in c.value for c in at.caption)
    assert service.calls == []


def test_the_default_mode_comes_from_settings(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_MODE", "adaptive")
    at = new_app().run()
    assert at.radio[0].value == "adaptive"
    ask(at, QUESTION)
    assert service.calls[0][2] == "adaptive"


def test_missing_knowledge_base_data_is_a_warning_not_a_crash(
    service: Service, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "nowhere"))
    at = new_app().run()
    assert not at.exception and any("Knowledge base data not found" in w.value for w in at.warning)


def test_invalid_settings_name_the_field_but_not_the_value(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DENSE_TOP_K", "banana-sk-live-123")
    at = new_app().run()
    assert any("dense_top_k" in e.value for e in at.error)
    assert "banana" not in page_text(at)


def test_tracing_state_is_shown_without_creating_a_client(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert any("no API key" in c.value for c in new_app().run().caption)
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-FAKE-0123456789")
    get_settings.cache_clear()  # settings are loaded once per process; a restart picks up new values
    assert any("LangSmith tracing: on (project atlasflow-assistant)" in c.value for c in new_app().run().caption)


# --- answering ---


def test_a_question_is_answered_once_and_rendered_with_status_and_sources(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    assert service.calls == [(QUESTION, [], "baseline")]
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    text = page_text(at)
    assert ANSWER in text and "Supporting sources (1)" in text
    assert ":green-badge[Answered]" in [m.value for m in at.markdown]  # how st.badge is rendered
    sources = next(e for e in at.expander if e.label == "Supporting sources (1)")
    assert "API Rate Limits" in sources.markdown[0].value and "18-api-rate-limits.md" in sources.markdown[0].value
    assert "lines 10-14" in sources.markdown[0].value
    assert "180 requests per minute" in sources.code[0].value  # the original evidence text


def test_the_selected_mode_is_used_and_recorded_with_each_answer(service: Service) -> None:
    at = new_app().run()
    at.radio[0].set_value("adaptive").run()
    ask(at, QUESTION)
    assert service.calls[0][2] == "adaptive"
    service.queue.append(make_turn("second", mode="baseline"))
    at.radio[0].set_value("baseline").run()
    ask(at, "second")
    assert service.calls[1][2] == "baseline"
    captions = [c.value for c in at.caption]
    assert "Adaptive RAG" in captions and "Baseline RAG" in captions  # each answer keeps the mode that produced it


def test_reruns_sidebar_changes_and_diagnostics_never_regenerate_answers(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    at.run()
    at.radio[0].set_value("adaptive").run()
    at.toggle[0].set_value(True).run()
    at.toggle[0].set_value(False).run()
    assert len(service.calls) == 1
    assert ANSWER in page_text(at)  # the stored answer is still shown


def test_example_questions_are_asked_exactly_once(service: Service) -> None:
    at = new_app().run()
    example = next(b for b in at.sidebar.button if b.label != "Clear conversation")
    example.click().run()
    assert [call[0] for call in service.calls] == [example.label]
    at.run()
    at.toggle[0].set_value(True).run()
    assert len(service.calls) == 1  # the queued example was consumed, not replayed


def test_follow_ups_receive_only_completed_exchanges(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    service.queue.append(
        make_turn(
            "oops",
            kind="error",
            error=PipelineError(kind="retrieval_failed", message="Evidence retrieval failed."),
        )
    )
    ask(at, "oops")
    ask(at, "And what about Enterprise?")
    assert service.calls[1][1] == [ConversationTurn(user=QUESTION, assistant=ANSWER)]
    assert service.calls[2][1] == [ConversationTurn(user=QUESTION, assistant=ANSWER)]  # the failed turn is skipped


def test_clear_conversation_removes_messages_and_history(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    button(at, "Clear conversation").click().run()
    assert not at.chat_message and not at.session_state["turns"] and not at.session_state["feedback"]
    ask(at, "fresh start")
    assert service.calls[-1][1] == []  # nothing from before the clear reaches the next question


def test_sessions_do_not_share_conversations(service: Service) -> None:
    first, second = new_app().run(), new_app().run()
    ask(first, QUESTION)
    assert len(first.chat_message) == 2
    second.run()
    assert not second.chat_message
    ask(second, "another visitor's question")
    assert service.calls[-1][1] == []  # the second visitor's history does not include the first's turn
    assert [t.original_question for t in second.session_state["turns"]] == ["another visitor's question"]


# --- clarification, errors and secrets ---


def test_a_clarification_request_is_shown_as_the_assistant_reply(service: Service) -> None:
    service.queue.append(make_turn("And that one?", kind="clarification", clarification="Which plan do you mean?"))
    at = ask(new_app().run(), "And that one?")
    assert "Which plan do you mean?" in page_text(at)


def test_errors_are_friendly_and_expose_no_internal_details(service: Service) -> None:
    secret = "sk-live-SECRET-RAW-PROVIDER-TEXT"
    service.queue.append(
        make_turn(
            kind="error",
            error=PipelineError(kind="strange_failure", message=f"provider said {secret}", details=["internal detail"]),
        )
    )
    at = ask(new_app().run(), QUESTION)
    assert at.error and "Something went wrong" in at.error[0].value
    assert secret not in page_text(at) and "internal detail" not in page_text(at)
    assert not at.get("feedback")  # no feedback widgets on a failed turn


def test_configured_secrets_never_appear_on_the_page(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI_KEY)
    monkeypatch.setenv("PINECONE_INDEX_NAME", "internal-index-name")
    at = ask(new_app().run(), QUESTION)
    at.toggle[0].set_value(True).run()
    assert FAKE_OPENAI_KEY not in str(at) and "internal-index-name" not in str(at)


def test_diagnostics_are_hidden_until_requested(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    assert not any(e.label == "Technical diagnostics" for e in at.expander)
    at.toggle[0].set_value(True).run()
    diagnostics = next(e for e in at.expander if e.label == "Technical diagnostics")
    text = "\n".join(m.value for m in diagnostics.markdown)
    assert "Original question" in text and "Tokens" in text and "unavailable" in text  # unreported usage, not zero
    assert "Total latency" in text and "Stage timings" in text


# --- feedback ---


def submit_feedback(at: AppTest, rating: int, comment: str = "") -> AppTest:
    at.get("feedback")[0].set_value(rating).run()
    if comment:
        at.text_input[0].set_value(comment)
    button(at, "Send feedback").click().run()
    return at


def test_feedback_is_recorded_once_for_the_session_when_tracing_is_off(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    assert button(at, "Send feedback").disabled  # a rating is required first
    submit_feedback(at, 1, "  very   clear ")
    (record,) = at.session_state["feedback"].values()
    assert (record.rating, record.comment, record.destination) == ("up", "very clear", "session_only")
    assert any("saved for this session only" in c.value for c in at.caption)
    assert not at.get("feedback") and not [b for b in at.button if b.label == "Send feedback"]  # no second submission
    at.run()
    assert len(at.session_state["feedback"]) == 1 and len(service.calls) == 1  # reruns neither resubmit nor regenerate


@pytest.mark.parametrize(
    ("destination", "wording"),
    [("langsmith", "was sent to LangSmith"), ("langsmith_failed", "sending it to LangSmith failed")],
)
def test_feedback_messages_never_overstate_what_happened(
    service: Service, monkeypatch: pytest.MonkeyPatch, destination: str, wording: str
) -> None:
    def fake_submit(settings: Any, turn: Any, rating: str, comment: Any, recorded: Any) -> Any:
        return chat.FeedbackRecord(turn_id=turn.turn_id, rating=rating, comment=None, destination=destination)  # type: ignore[arg-type]

    monkeypatch.setattr(chat, "submit_feedback", fake_submit)
    at = submit_feedback(ask(new_app().run(), QUESTION), 0)
    assert any(wording in c.value for c in at.caption)
    assert at.session_state["feedback"] and "Total" not in page_text(at)


def test_a_failed_feedback_submission_does_not_remove_the_answer(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        chat,
        "submit_feedback",
        lambda settings, turn, rating, comment, recorded: chat.FeedbackRecord(
            turn_id=turn.turn_id, rating="up", destination="langsmith_failed"
        ),
    )
    at = submit_feedback(ask(new_app().run(), QUESTION), 1)
    assert ANSWER in page_text(at) and len(service.calls) == 1


def test_feedback_for_each_answer_is_independent(service: Service) -> None:
    at = ask(new_app().run(), QUESTION)
    at = ask(at, GROWTH_QUESTION)
    assert len(at.get("feedback")) == 2
    submit_feedback(at, 0)
    assert len(at.session_state["feedback"]) == 1 and len(at.get("feedback")) == 1  # the other answer can still be rated
