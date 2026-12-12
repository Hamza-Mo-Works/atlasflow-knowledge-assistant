"""Basic input validation shared by every RAG configuration.

This is deliberately minimal (Phase 3). Prompt-injection resistance currently comes
from the system prompt and from treating all user input and retrieved text as
untrusted data; dedicated guardrails and adversarial tests follow in a later phase.
No filter can fully prevent prompt injection.
"""

import unicodedata


class InputValidationError(ValueError):
    """Raised for a rejected question. The message is safe to show to the user."""


def validate_question(question: object, max_chars: int) -> str:
    """Return the normalized question or raise ``InputValidationError``.

    Rejects non-strings, empty/whitespace-only input and input longer than ``max_chars``
    (measured after normalization). Control characters (including NUL, which can break
    downstream clients) are replaced by spaces; newlines and tabs are kept.
    """
    if not isinstance(question, str):
        raise InputValidationError("The question must be text.")
    cleaned = "".join(
        " " if unicodedata.category(ch) == "Cc" and ch not in "\n\t" else ch for ch in question
    ).strip()
    if not cleaned:
        raise InputValidationError("Please enter a question.")
    if len(cleaned) > max_chars:
        raise InputValidationError(
            f"The question is too long ({len(cleaned)} characters; the limit is {max_chars})."
        )
    return cleaned
