"""AtlasFlow Knowledge Assistant: Streamlit user interface.

Run with:  streamlit run app.py

This file is only the UI. Every answer comes from ``atlasflow.chat.answer_turn`` (conversation resolution
+ the existing ``answer_question`` for the selected mode). All per-user state lives in ``st.session_state``:
the conversation, the feedback already given and the selected options. Nothing here is shared between
browser sessions except read-only, process-wide caches of the knowledge base and the service clients.

Reruns (feedback clicks, sidebar changes, toggling diagnostics) re-render stored turns; they never call the
model again. A new answer is generated only when the chat box or an example button submits a question.
"""

import logging

import streamlit as st
from pydantic import ValidationError

from atlasflow import chat
from atlasflow.config import Settings, get_settings
from atlasflow.logging_setup import configure_logging
from atlasflow.presentation import (
    adaptive_rows,
    baseline_rows,
    escape_markdown,
    friendly_error,
    headline,
    rerank_summary,
    safe_markdown,
    source_title,
    token_summary,
)
from atlasflow.schemas import ChatTurn
from atlasflow.tracing import tracing_state

logger = logging.getLogger(__name__)

MODE_LABELS = {"adaptive": "Adaptive RAG", "baseline": "Baseline RAG"}
MODE_HELP = (
    "Baseline: dense retrieval and grounded answer. "
    "Adaptive: adds keyword search, rank fusion, reranking, source authority and an evidence check."
)
EXAMPLE_QUESTIONS = [
    "What is the current API rate limit for the Growth plan?",
    "What was the Growth plan API rate limit in October 2025?",
    "What is the refund policy for annual subscriptions?",
    "How long are audit logs retained on the Enterprise plan?",
]
FOLLOW_UP_HINT = "After an answer, try a follow-up such as: And what about the Enterprise plan?"
FEEDBACK_MESSAGES = {
    "langsmith": "Thanks. Your feedback was sent to LangSmith.",
    "session_only": "Thanks. Your feedback is saved for this session only (LangSmith tracing is off).",
    "langsmith_failed": "Thanks. Your feedback is saved for this session only; sending it to LangSmith failed.",
}


# --- State ---


def load_settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as exc:  # report setting names only, never their values
        fields = ", ".join(".".join(str(part) for part in error["loc"]) for error in exc.errors())
        st.error(f"The application settings are invalid. Please check: {fields}.")
        st.stop()


def init_state(settings: Settings) -> None:
    st.session_state.setdefault("turns", [])  # list[ChatTurn]
    st.session_state.setdefault("feedback", {})  # turn_id -> FeedbackRecord
    st.session_state.setdefault("mode", settings.rag_mode)
    st.session_state.setdefault("show_diagnostics", False)
    st.session_state.setdefault("enable_tracing", settings.langsmith_tracing)


@st.cache_resource
def _tracing_settings_variant(settings_id: int, enabled: bool, _settings: Settings) -> Settings:
    return _settings.model_copy(update={"langsmith_tracing": enabled})


def get_request_settings(settings: Settings) -> Settings:
    enabled = bool(st.session_state.get("enable_tracing", settings.langsmith_tracing))
    if enabled == settings.langsmith_tracing:
        return settings
    return _tracing_settings_variant(id(settings), enabled, settings)


def queue_question(question: str) -> None:
    st.session_state["pending_question"] = question


def clear_conversation() -> None:
    st.session_state["turns"] = []
    st.session_state["feedback"] = {}
    st.session_state.pop("pending_question", None)


def submit_feedback_for(turn_id: str) -> None:
    """Button callback: runs once per click. A turn that already has feedback is ignored."""
    turn = next((t for t in st.session_state["turns"] if t.turn_id == turn_id), None)
    rating_index = st.session_state.get(f"rating_{turn_id}")
    if turn is None or rating_index is None:
        return
    record = chat.submit_feedback(
        get_request_settings(get_settings()),
        turn,
        "up" if rating_index == 1 else "down",
        st.session_state.get(f"comment_{turn_id}"),
        st.session_state["feedback"],
    )
    if record is not None:
        st.session_state["feedback"][turn_id] = record


# --- Sidebar ---


def render_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.header("AtlasFlow")
        st.radio(
            "RAG mode",
            options=list(MODE_LABELS),
            format_func=MODE_LABELS.__getitem__,
            key="mode",
            help=MODE_HELP,
        )
        st.toggle("Show technical diagnostics", key="show_diagnostics")
        st.toggle(
            "Enable LangSmith tracing",
            key="enable_tracing",
            disabled=settings.langsmith_api_key is None,
            help="Control tracing for new requests in this session.",
        )
        st.button("Clear conversation", on_click=clear_conversation, width="stretch")

        st.subheader("Example questions")
        for number, question in enumerate(EXAMPLE_QUESTIONS):
            st.button(question, key=f"example_{number}", on_click=queue_question, args=(question,), width="stretch")
        st.caption(FOLLOW_UP_HINT)

        st.divider()
        corpus = chat.load_corpus(settings)
        if corpus is None:
            st.warning("Knowledge base data not found. Run ingestion and indexing first (see the README).")
        else:
            documents = len({chunk.doc_id for chunk in corpus.chunks})
            st.caption(
                f"Knowledge base: {documents} document{'s' if documents != 1 else ''}, "
                f"{len(corpus.chunks)} section{'s' if len(corpus.chunks) != 1 else ''}."
            )
        state = tracing_state(get_request_settings(settings))
        if state == "enabled":
            st.caption(f"LangSmith tracing: on (project {settings.langsmith_project}).")
        elif state == "misconfigured":
            st.caption("LangSmith tracing: off (it is enabled but no API key is configured).")
        else:
            st.caption("LangSmith tracing: off.")


# --- One assistant message ---


def render_sources(turn: ChatTurn) -> None:
    if turn.result is None or not turn.result.sources:
        return
    with st.expander(f"Supporting sources ({len(turn.result.sources)})"):
        for number, source in enumerate(turn.result.sources, start=1):
            title = source_title(
                number,
                escape_markdown(source.doc_title),
                escape_markdown(source.filename),
                [escape_markdown(part) for part in source.section_path],
                source.line_start,
                source.line_end,
            )
            st.markdown(f"**{title}**")
            st.code(source.text, language=None, wrap_lines=True)


def render_diagnostics(turn: ChatTurn) -> None:
    with st.expander("Technical diagnostics"):
        resolution = turn.resolution
        st.markdown(f"**Mode:** {MODE_LABELS[turn.mode]}")
        st.markdown(f"**Original question:** {safe_markdown(turn.original_question)}")
        st.markdown(
            f"**Standalone question:** {safe_markdown(turn.standalone_question or '(none)')} "
            f"({resolution.outcome}; {resolution.history_turns_used} history turn(s) considered; "
            f"{'one reformulation call' if resolution.model_called else 'no reformulation call'})"
        )
        if resolution.failure:
            st.markdown(f"**Resolution failure:** {resolution.failure}")
        if turn.corpus_sha256:
            st.markdown(f"**Corpus version:** `{turn.corpus_sha256[:16]}`")
        result = turn.result
        if result is not None:
            context_ids = set(result.context_chunk_ids)
            diagnostics = result.diagnostics
            if diagnostics is None:
                st.markdown("**Retrieval (dense similarity):**")
                st.dataframe(baseline_rows(result.retrieved, context_ids), hide_index=True)
            else:
                for number, attempt in enumerate(diagnostics.attempts, start=1):
                    st.markdown(f"**Search {number} ({attempt.kind}):** {safe_markdown(attempt.query)}")
                    st.markdown(f"Reranking: {rerank_summary(attempt)}")
                    st.dataframe(adaptive_rows(attempt, context_ids), hide_index=True)
                for record in diagnostics.assessments:
                    if record.assessment is None:
                        st.markdown(f"Evidence assessment ({record.stage}): unavailable ({record.failure})")
                    else:
                        a = record.assessment
                        missing = "; ".join(a.missing_information) or "none"
                        st.markdown(
                            safe_markdown(
                                f"Evidence assessment ({record.stage}): {a.evidence_status}. "
                                f"Missing: {missing}. Retry decision: {record.retry_decision or 'n/a'}."
                            )
                        )
                st.markdown(
                    f"**Retries:** {diagnostics.retry_count}"
                    + (f" (query: {safe_markdown(diagnostics.rewritten_query)})" if diagnostics.rewritten_query else "")
                )
                if diagnostics.degraded:
                    st.markdown("**Degraded paths:** " + ", ".join(diagnostics.degraded))
            if result.claims:
                st.markdown("**Claims and their sources:**")
                for claim in result.claims:
                    st.markdown(safe_markdown(f"- {claim.text} `{', '.join(claim.chunk_ids)}`"))
            if result.timings_ms:
                st.markdown("**Stage timings (ms):** " + ", ".join(f"{k} {v}" for k, v in result.timings_ms.items()))
        st.markdown(f"**Tokens:** {token_summary(turn)}. Embedding tokens are not tracked.")
        st.markdown(f"**Total latency:** {turn.latency_ms} ms")
        if turn.trace.run_id:
            st.markdown(f"**LangSmith run:** `{turn.trace.run_id}`")


def render_feedback(turn: ChatTurn) -> None:
    record = st.session_state["feedback"].get(turn.turn_id)
    if record is not None:
        st.caption(FEEDBACK_MESSAGES[record.destination])
        return
    rating = st.feedback("thumbs", key=f"rating_{turn.turn_id}")
    st.text_input(
        "Optional comment",
        key=f"comment_{turn.turn_id}",
        max_chars=chat.FEEDBACK_COMMENT_MAX_CHARS,
        placeholder="Optional comment (what was good or wrong?)",
        label_visibility="collapsed",
    )
    st.button(
        "Send feedback",
        key=f"send_{turn.turn_id}",
        on_click=submit_feedback_for,
        args=(turn.turn_id,),
        disabled=rating is None,
    )


def render_assistant(turn: ChatTurn) -> None:
    label, colour, meaning = headline(turn)
    result = turn.result
    if turn.kind == "error":
        st.error(friendly_error(turn.error) if turn.error else meaning)
    else:
        st.badge(label, color=colour)
        if turn.kind == "clarification":
            st.markdown(safe_markdown(turn.clarification_question or ""))
        elif result is not None:
            st.markdown(safe_markdown(result.answer))
            if result.conflict_resolved:
                st.caption("Sources disagreed; the evidence resolves it (see the answer).")
            if result.limitations:
                st.markdown("**Limitations**")
                for item in result.limitations:
                    st.markdown(safe_markdown(f"- {item}"))
    if result is not None:
        for warning in result.warnings:
            st.caption(f"Note: {safe_markdown(warning)}")
    if turn.original_question != turn.standalone_question and turn.standalone_question:
        st.caption(f"Understood as: {safe_markdown(turn.standalone_question)}")
    st.caption(f"{MODE_LABELS[turn.mode]}")
    render_sources(turn)
    if st.session_state["show_diagnostics"]:
        render_diagnostics(turn)
    if turn.kind != "error":
        render_feedback(turn)


def render_turn(turn: ChatTurn) -> None:
    with st.chat_message("user"):
        st.markdown(safe_markdown(turn.original_question))
    with st.chat_message("assistant"):
        render_assistant(turn)


# --- Page ---


def main() -> None:
    st.set_page_config(page_title="AtlasFlow Knowledge Assistant", layout="centered")
    settings = load_settings()
    configure_logging(settings.log_level)
    init_state(settings)
    render_sidebar(settings)
    request_settings = get_request_settings(settings)

    st.title("AtlasFlow Knowledge Assistant")
    st.caption("Answers come only from the AtlasFlow knowledge base. Check the supporting sources.")

    for turn in st.session_state["turns"]:
        render_turn(turn)

    typed = st.chat_input("Ask a question about AtlasFlow", max_chars=settings.max_query_chars)
    question = typed or st.session_state.pop("pending_question", None)
    if question:
        history = chat.completed_history(st.session_state["turns"])
        with st.chat_message("user"):
            st.markdown(safe_markdown(question))
        with st.chat_message("assistant"):
            with st.spinner("Searching the knowledge base..."):
                turn = chat.answer_turn(question, history, st.session_state["mode"], settings=request_settings)
            st.session_state["turns"].append(turn)
            render_assistant(turn)


main()
