"""Grounded answer generation with LangChain ``ChatOpenAI`` and Pydantic structured output.

Uses OpenAI native structured outputs (``json_schema``, strict) and sends only
parameters every supported chat model accepts (no ``temperature``; the output
budget is ``ANSWER_MAX_OUTPUT_TOKENS``). Refusals, truncated/malformed/empty output
and service errors raise ``GenerationError`` / ``ExternalServiceError``; no answer is
ever invented to cover a failure. One model call per question.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import openai
from langchain_core.exceptions import ModelRefusalError, OutputParserException
from pydantic import ValidationError

from atlasflow.clients import get_chat_model
from atlasflow.config import Settings
from atlasflow.errors import AtlasFlowError, classify_exception, describe_exception
from atlasflow.rag.prompts import build_messages
from atlasflow.schemas import LLMAnswer, RetrievedChunk, TokenUsage

logger = logging.getLogger(__name__)

GenerationFailure = Literal["refusal", "truncated", "malformed_output", "empty_output"]

_FAILURE_MESSAGES: dict[str, str] = {
    "refusal": "The model declined to answer this request.",
    "truncated": "The model's reply was cut off before it was complete.",
    "malformed_output": "The model returned a response that did not match the required format.",
    "empty_output": "The model returned an empty answer.",
}


class GenerationError(AtlasFlowError):
    """The model call completed but did not yield a usable structured answer."""

    def __init__(self, kind: GenerationFailure) -> None:
        self.kind: GenerationFailure = kind
        super().__init__(_FAILURE_MESSAGES[kind])


@dataclass(frozen=True)
class GenerationResult:
    answer: LLMAnswer
    usage: TokenUsage | None


def _usage(raw: Any) -> TokenUsage | None:
    meta = getattr(raw, "usage_metadata", None)
    if not meta:
        return None
    return TokenUsage(
        input_tokens=int(meta.get("input_tokens", 0)),
        output_tokens=int(meta.get("output_tokens", 0)),
        total_tokens=int(meta.get("total_tokens", 0)),
    )


def _finish_reason(raw: Any) -> str | None:
    metadata = getattr(raw, "response_metadata", None) or {}
    return metadata.get("finish_reason")


def _parse_output(output: Any) -> GenerationResult:
    """Turn the ``include_raw`` structured-output dict into a validated ``LLMAnswer``."""
    if not isinstance(output, dict):
        raise GenerationError("malformed_output")
    raw, parsed, parsing_error = output.get("raw"), output.get("parsed"), output.get("parsing_error")
    truncated = _finish_reason(raw) == "length"

    if isinstance(parsing_error, ModelRefusalError):
        raise GenerationError("refusal")
    if parsing_error is not None:
        logger.warning("Structured output parsing failed: %s", describe_exception(parsing_error))
        raise GenerationError("truncated" if truncated else "malformed_output")
    if parsed is None:
        if (getattr(raw, "additional_kwargs", None) or {}).get("refusal"):
            raise GenerationError("refusal")
        raise GenerationError("truncated" if truncated else "empty_output")

    try:
        answer = parsed if isinstance(parsed, LLMAnswer) else LLMAnswer.model_validate(parsed)
    except ValidationError as exc:
        raise GenerationError("malformed_output") from exc
    if not answer.answer.strip():
        raise GenerationError("empty_output")
    return GenerationResult(answer=answer, usage=_usage(raw))


def generate_answer(
    question: str,
    evidence: Sequence[RetrievedChunk],
    settings: Settings,
    *,
    chat_model: Any | None = None,
) -> GenerationResult:
    """Generate a structured, grounded answer from ``evidence`` (which must be non-empty)."""
    if not evidence:
        raise ValueError("generate_answer requires at least one evidence chunk")
    model = chat_model if chat_model is not None else get_chat_model(settings)
    structured = model.with_structured_output(
        LLMAnswer, method="json_schema", strict=True, include_raw=True
    )
    try:
        output = structured.invoke(build_messages(question, evidence))
    # With the installed SDK, refusals, truncation, content filtering and unparsable
    # output are RAISED from the model call (not returned as ``parsing_error``).
    except (ModelRefusalError, openai.ContentFilterFinishReasonError) as exc:
        raise GenerationError("refusal") from exc
    except openai.LengthFinishReasonError as exc:
        raise GenerationError("truncated") from exc
    except (ValidationError, OutputParserException) as exc:
        raise GenerationError("malformed_output") from exc
    except Exception as exc:  # noqa: BLE001 - classified into a safe error
        raise classify_exception("OpenAI", "generate answer", exc) from exc
    return _parse_output(output)
