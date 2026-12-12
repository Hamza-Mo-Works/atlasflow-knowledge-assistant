"""Conversation memory: resolve context-dependent follow-ups into standalone questions.

History is used for query understanding ONLY. A previous assistant message is never evidence: it is
never placed in the evidence, assessment or generation prompts, and every answer is generated from
freshly retrieved knowledge base chunks and checked by citation validation.

Flow (shared by Baseline and Adaptive, because it runs before ``answer_question``):

1. keep only the most recent ``HISTORY_TURNS`` completed exchanges within ``CONVERSATION_MAX_CHARS``;
2. a lightweight, deterministic cue check decides whether the question depends on that history;
3. a standalone question needs NO model call; a context-dependent one costs exactly ONE structured
   reformulation call (the approved prompt in ``rag.prompts``);
4. the reply is validated in Python. If it is unusable or the call fails, no answer is attempted
   and no question is invented: the result is ``clarification`` or ``failed``.

The cue check is a heuristic. It can miss a follow-up written without any cue ("Does Enterprise get
more?" is caught by "more"; "Enterprise plan then" is not) and then the literal question is answered
(or abstained on) on its own. It can also flag a standalone question, which costs one call whose reply
is "unchanged". The reformulated question is untrusted input to the same grounded pipeline.
"""

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from atlasflow.clients import get_chat_model
from atlasflow.config import ConfigError, Settings
from atlasflow.errors import ExternalServiceError
from atlasflow.rag.generation import GenerationError, run_structured
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.rag.prompts import build_reformulation_messages
from atlasflow.schemas import ConversationResolution, ConversationTurn, ResolutionRecord

logger = logging.getLogger(__name__)

_ELLIPSIS = "…"
_WORD = re.compile(r"[a-z0-9']+")

# Cues that a question leans on earlier turns.
_OPENING_WORDS = frozenset({"and", "also", "but", "so", "then", "or", "plus"})
_OPENING_PAIRS = frozenset(
    {("what", "about"), ("how", "about"), ("what", "if"), ("same", "for"), ("same", "with"), ("what", "else")}
)
_REFERENCE_WORDS = frozenset(
    {
        "it", "its", "they", "them", "their", "this", "that", "these", "those", "there",
        "same", "former", "latter", "above", "previous", "earlier", "another", "other", "else",
        "instead", "again", "too", "more", "less", "higher", "lower",
    }
)  # fmt: skip
# A very short question that does not open like a full question ("Enterprise?") is context-dependent.
_QUESTION_OPENERS = frozenset(
    {"what", "how", "who", "when", "where", "which", "why", "can", "could", "does", "do", "is", "are",
     "should", "will", "may", "am", "was", "were"}
)  # fmt: skip
_SHORT_QUESTION_WORDS = 3


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + _ELLIPSIS


def bound_history(history: Sequence[ConversationTurn], settings: Settings) -> list[ConversationTurn]:
    """The most recent completed turns that fit the configured turn and size limits (oldest first).

    Newest turns win. A single message is clipped to a quarter of ``CONVERSATION_MAX_CHARS``, so the
    newest exchange always fits and no one long answer can crowd out the rest.
    """
    per_message = settings.conversation_max_chars // 4
    kept: list[ConversationTurn] = []
    used = 0
    for turn in reversed(list(history)[-settings.history_turns :]):
        clipped = ConversationTurn(user=_clip(turn.user, per_message), assistant=_clip(turn.assistant, per_message))
        size = len(clipped.user) + len(clipped.assistant)
        if kept and used + size > settings.conversation_max_chars:
            break
        kept.append(clipped)
        used += size
    return kept[::-1]


def history_size(history: Sequence[ConversationTurn]) -> int:
    return sum(len(turn.user) + len(turn.assistant) for turn in history)


def needs_reformulation(question: str, history: Sequence[ConversationTurn]) -> bool:
    """Lightweight check (no model call): does ``question`` look like it depends on earlier turns?"""
    if not history:
        return False
    words = _WORD.findall(question.casefold())
    if not words:
        return False
    if words[0] in _OPENING_WORDS or tuple(words[:2]) in _OPENING_PAIRS:
        return True
    if any(word in _REFERENCE_WORDS for word in words):
        return True
    return len(words) <= _SHORT_QUESTION_WORDS and words[0] not in _QUESTION_OPENERS


def _failure_label(exc: Exception) -> str:
    """A short, sanitized label (never provider text)."""
    if isinstance(exc, ConfigError):
        return "configuration"
    return str(getattr(exc, "kind", "unknown"))


def _same_question(a: str, b: str) -> bool:
    return " ".join(a.casefold().split()) == " ".join(b.casefold().split())


def resolve_question(
    question: str,
    history: Sequence[ConversationTurn],
    settings: Settings,
    *,
    chat_model: Any | None = None,
) -> ResolutionRecord:
    """Resolve ``question`` (already validated) against ``history``. Never raises for expected failures.

    Makes at most one model call, and none when the question is standalone.
    """
    started = time.perf_counter()
    bounded = bound_history(history, settings)
    base: dict[str, Any] = {
        "original_question": question,
        "history_turns_used": len(bounded),
        "history_chars": history_size(bounded),
    }

    def done(**fields: Any) -> ResolutionRecord:
        return ResolutionRecord(**base, **fields, duration_ms=round((time.perf_counter() - started) * 1000, 1))

    if not needs_reformulation(question, bounded):
        return done(outcome="standalone", standalone_question=question)

    try:
        model = chat_model if chat_model is not None else get_chat_model(settings)
        parsed, usage = run_structured(
            model,
            ConversationResolution,
            build_reformulation_messages(question, bounded),
            run_name="conversation_resolution",
        )
    except (ConfigError, ExternalServiceError, GenerationError) as exc:
        failure = _failure_label(exc)
        logger.warning("Conversation resolution failed (%s); no answer will be attempted.", failure)
        return done(outcome="failed", standalone_question=None, model_called=True, failure=failure)
    assert isinstance(parsed, ConversationResolution)

    fields: dict[str, Any] = {"model_called": True, "usage": usage}
    if parsed.needs_clarification:
        clarification = _clip((parsed.clarification_question or "").strip(), settings.max_query_chars)
        return done(outcome="clarification", standalone_question=None, clarification_question=clarification, **fields)
    if not parsed.rewritten:
        return done(outcome="unchanged", standalone_question=question, **fields)
    try:
        standalone = validate_question(parsed.standalone_question, settings.max_query_chars)
    except InputValidationError:
        logger.warning("Conversation resolution returned an unusable standalone question.")
        return done(outcome="failed", standalone_question=None, failure="invalid_standalone_question", **fields)
    if _same_question(standalone, question):
        return done(outcome="unchanged", standalone_question=question, **fields)
    return done(outcome="resolved", standalone_question=standalone, **fields)
