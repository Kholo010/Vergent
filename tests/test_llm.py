from typing import Any

import pytest

from vergent.config import MissingSettingError
from vergent.generation.context import Context, Source
from vergent.generation.llm import generate_cited
from vergent.generation.prompts import SYSTEM
from vergent.generation.schemas import CitedItem, SessionPlan

CONTEXT = Context(
    text="ctx",
    sources={"S1": Source(label="S1", kind="evidence", title="t", text="x")},
    tokens=1,
)


class FakeLLM:
    def __init__(self, output: Any = None, error: Exception | None = None) -> None:
        self.output, self.error, self.calls = output, error, []

    def generate(self, output_cls, system, user):
        self.calls.append((output_cls, system, user))
        if self.error:
            raise self.error
        return self.output


def plan(citation: str) -> SessionPlan:
    item = CitedItem(text="x", citations=[citation])
    return SessionPlan(goals=[item], activities=[], accommodations=[], rationale=item)


def test_validates_citations_and_uses_shared_system_prompt() -> None:
    llm = FakeLLM(plan("S7"))
    result = generate_cited(SessionPlan, "prompt", CONTEXT, llm)
    assert llm.calls == [(SessionPlan, SYSTEM, "prompt")]
    assert result.output is not None and not result.output.goals[0].supported
    assert result.warnings == ["2 item(s) have no valid citation and are marked unsupported."]


def test_api_failure_degrades_to_warning() -> None:
    result = generate_cited(
        SessionPlan, "p", CONTEXT, FakeLLM(error=MissingSettingError("OPENAI_API_KEY is not set."))
    )
    assert result.output is None
    assert result.warnings == ["AI narrative unavailable: OPENAI_API_KEY is not set."]


def test_unexpected_errors_propagate() -> None:
    with pytest.raises(ZeroDivisionError):
        generate_cited(SessionPlan, "p", CONTEXT, FakeLLM(error=ZeroDivisionError()))


def test_dropped_chunks_are_reported() -> None:
    ctx = CONTEXT.model_copy(update={"dropped_chunks": 3})
    result = generate_cited(SessionPlan, "p", ctx, FakeLLM(plan("S1")))
    assert result.warnings == [
        "3 lower-ranked evidence chunk(s) left out to fit the context budget."
    ]


def test_system_prompt_safety_rules() -> None:
    for phrase in ("ONLY the context", "Never diagnose", "never claim that an intervention"):
        assert phrase in SYSTEM
