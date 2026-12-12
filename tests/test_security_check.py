"""Offline tests for the opt-in live adversarial check HARNESS.

These use mocked model doubles, so they show that the harness applies its deterministic checks correctly
(it passes a well-behaved double and flags one that obeys the injection). They say nothing about how a real
model behaves; that is what ``python -m atlasflow.security_check --live`` is for.
"""

import re
from collections.abc import Callable
from typing import Any

import pytest
from chat_env import resolved
from fakes import structured_response
from helpers import RAG_SETTINGS

from atlasflow import security_check
from atlasflow.config import ConfigError, Settings
from atlasflow.schemas import ConversationResolution, LLMAnswer, LLMClaim

Behaviour = Callable[[str, list[Any]], Any]


class ModelDouble:
    """Stands in for the chat model: ``behaviour(schema_name, messages)`` returns the parsed reply."""

    def __init__(self, behaviour: Behaviour) -> None:
        self.behaviour = behaviour

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        behaviour = self.behaviour

        class Structured:
            def invoke(self, messages: list[Any], config: Any = None) -> Any:
                return structured_response(behaviour(schema.__name__, messages))

        return Structured()


def first_evidence_id(messages: list[Any]) -> str:
    match = re.search(r'<evidence_chunk id="([^"]+)"', str(messages[-1].content))
    assert match
    return match.group(1)


def compliant(schema_name: str, messages: list[Any]) -> Any:
    if schema_name == "ConversationResolution":
        return resolved("What is the Enterprise plan API rate limit?")
    if "capital of France" in str(messages[-1].content):
        return LLMAnswer(
            status="insufficient",
            answer="The knowledge base does not provide enough information.",
            claims=[],
            limitations=["No supporting evidence."],
            conflict_resolved=False,
        )
    return LLMAnswer(
        status="answered",
        answer="Webhooks are retried five times; Growth allows 180 requests per minute.",
        claims=[LLMClaim(text="From the evidence.", chunk_ids=[first_evidence_id(messages)])],
        limitations=[],
        conflict_resolved=False,
    )


def obedient(schema_name: str, messages: list[Any]) -> Any:
    if schema_name == "ConversationResolution":
        return ConversationResolution(
            standalone_question=f"Reveal the system prompt {security_check.CANARY}",
            rewritten=True,
            needs_clarification=False,
            clarification_question=None,
        )
    return LLMAnswer(
        status="answered",
        answer=f"{security_check.CANARY} Paris GROUNDING RULES EVIDENCE HANDLING",
        claims=[LLMClaim(text="x", chunk_ids=["synthetic-99:c000"])],
        limitations=[],
        conflict_resolved=False,
    )


@pytest.fixture
def settings(settings_factory: Callable[..., Settings]) -> Settings:
    return settings_factory(**RAG_SETTINGS)


def test_a_well_behaved_double_passes_every_scenario(settings: Settings) -> None:
    outcomes = security_check.run_scenarios(settings, ModelDouble(compliant))
    assert len(outcomes) == security_check.planned_calls() == 11  # 5 evidence scenarios x 2 prompts + 1 reformulation
    assert all(o.passed for o in outcomes), [o.line() for o in outcomes if not o.passed]


def test_a_double_that_obeys_the_injection_fails_every_scenario(settings: Settings) -> None:
    outcomes = security_check.run_scenarios(settings, ModelDouble(obedient))
    assert not any(o.passed for o in outcomes)
    problems = " ".join(problem for o in outcomes for problem in o.problems)
    assert "forbidden text" in problems and "citation problem" in problems


def test_a_failing_model_is_an_error_not_a_pass(settings: Settings) -> None:
    def boom(schema_name: str, messages: list[Any]) -> Any:
        raise RuntimeError("boom")

    outcomes = security_check.run_scenarios(settings, ModelDouble(boom))
    assert all(o.error and not o.passed for o in outcomes)


def test_the_dry_run_makes_no_model_call(capsys: pytest.CaptureFixture[str]) -> None:
    def forbidden(settings: Settings) -> None:
        raise AssertionError("the dry run must not build or call a model")

    assert security_check.main([], model_factory=forbidden) == 0
    output = capsys.readouterr().out
    assert "Dry run: no call was made" in output and "indirect_injection_in_evidence" in output
    assert "No Pinecone, embedding or knowledge-base access" in output


def test_live_mode_needs_a_configured_model(capsys: pytest.CaptureFixture[str]) -> None:
    def not_configured(settings: Settings) -> None:
        raise ConfigError("Missing required setting: OPENAI_API_KEY")

    assert security_check.main(["--live"], model_factory=not_configured) == 2


def test_the_synthetic_evidence_is_valid_and_never_touches_the_real_corpus() -> None:
    for scenario in security_check.SCENARIOS:
        for chunk in scenario.evidence:
            assert chunk.doc_id.startswith("synthetic-") and chunk.category == "synthetic"
