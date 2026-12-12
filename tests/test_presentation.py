"""Offline tests for the pure UI helpers (no Streamlit)."""

import pytest
from chat_env import make_turn
from helpers import make_chunk

from atlasflow import presentation
from atlasflow.schemas import PipelineError, RetrievedChunk, TokenUsage

# --- output hygiene: model text is rendered without images, clickable links or auto-loading URLs ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("![x](https://evil.example/p.png?q=secret)", "[image removed: x]"),
        ("[click here](https://evil.example/steal)", "click here (`https://evil.example/steal`)"),
        ("see https://evil.example/path?q=1 for details", "see `https://evil.example/path?q=1` for details"),
        ("Use **bold**, `code` and a [guide](https://x.example/a).", "Use **bold**, `code` and a guide (`https://x.example/a`)."),
        ("no urls here", "no urls here"),
    ],
)
def test_images_and_links_are_made_inert(text: str, expected: str) -> None:
    assert presentation.safe_markdown(text) == expected


def test_escape_markdown_shows_names_literally() -> None:
    assert presentation.escape_markdown("18-api_rate_limits [v2] *draft*") == r"18-api\_rate\_limits \[v2\] \*draft\*"


# --- headlines, errors and token summaries ---


@pytest.mark.parametrize("status", sorted(presentation.STATUS_DISPLAY))
def test_every_evidence_status_has_a_label(status: str) -> None:
    label, colour, meaning = presentation.headline(make_turn(status=status))
    assert (label, colour, meaning) == presentation.STATUS_DISPLAY[status] and label and meaning


def test_clarification_and_error_headlines() -> None:
    assert presentation.headline(make_turn(kind="clarification", clarification="Which plan?"))[0] == "Needs clarification"
    error = PipelineError(kind="citation_validation_failed", message="raw", details=["claim 1 cites doc-99:c000"])
    label, colour, meaning = presentation.headline(make_turn(kind="error", error=error))
    assert (label, colour) == ("Could not answer", "red") and "doc-99" not in meaning


def test_unknown_error_kinds_never_show_their_raw_message() -> None:
    raw = PipelineError(kind="something_new", message="OpenAI said sk-live-SECRET-123 is wrong")
    assert "SECRET" not in presentation.friendly_error(raw)
    assert presentation.friendly_error(PipelineError(kind="invalid_input", message="Please enter a question.")) == (
        "Please enter a question."
    )


def test_token_summary_reports_unavailable_usage_not_zero() -> None:
    turn = make_turn()
    assert presentation.token_summary(turn).startswith("unavailable")
    with_usage = turn.model_copy(update={"token_usage": TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7)})
    assert presentation.token_summary(with_usage) == "input 5, output 2, total 7"
    incomplete = with_usage.model_copy(update={"token_usage_complete": False})
    assert "incomplete" in presentation.token_summary(incomplete)


def test_baseline_rows_mark_the_context() -> None:
    hits = [RetrievedChunk(rank=i, score=0.9 - i / 10, chunk=make_chunk(1, i - 1)) for i in (1, 2)]
    rows = presentation.baseline_rows(hits, {"doc-01:c000"})
    assert [row["in context"] for row in rows] == [True, False] and rows[0]["cosine"] == 0.8
