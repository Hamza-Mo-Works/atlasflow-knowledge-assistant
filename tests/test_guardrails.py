"""Offline tests for basic input validation."""

import pytest

from atlasflow.rag.guardrails import InputValidationError, validate_question


def test_valid_question_is_returned_trimmed() -> None:
    assert validate_question("  How long are audit logs kept?\n", 1000) == "How long are audit logs kept?"


@pytest.mark.parametrize("question", ["", "   ", "\n\t \r\n", "\x00\x01"])
def test_empty_and_whitespace_only_questions_are_rejected(question: str) -> None:
    with pytest.raises(InputValidationError, match="enter a question"):
        validate_question(question, 1000)


@pytest.mark.parametrize("value", [None, 42, 3.14, b"bytes", ["list"], {"q": "x"}, True])
def test_non_string_input_is_rejected(value: object) -> None:
    with pytest.raises(InputValidationError, match="must be text"):
        validate_question(value, 1000)


def test_length_limit_is_enforced_after_normalization() -> None:
    assert validate_question("a" * 100, 100) == "a" * 100
    with pytest.raises(InputValidationError, match=r"101 characters; the limit is 100"):
        validate_question("a" * 101, 100)
    assert validate_question("   " + "a" * 100 + "   ", 100) == "a" * 100  # padding is not counted


def test_control_characters_are_replaced_but_newlines_and_tabs_kept() -> None:
    assert validate_question("a\x00b\x07c\rd\ne\tf", 100) == "a b c d\ne\tf"


def test_non_ascii_text_is_preserved() -> None:
    assert validate_question("Wie lange werden Audit-Logs gespeichert? 日本語", 100).endswith("日本語")


def test_validation_messages_are_safe_to_show_users() -> None:
    with pytest.raises(InputValidationError) as raised:
        validate_question("x" * 5000, 100)
    assert "x" * 50 not in str(raised.value)  # the input is not echoed back
