from typing import Any

from vergent.generation.citations import check_citations, unsupported_items
from vergent.generation.schemas import CitedItem, SessionPlan

VALID = {"P1", "M1", "S1", "S2"}


def item(text: str, citations: list[str]) -> CitedItem:
    return CitedItem(text=text, citations=citations)


def plan(**overrides) -> SessionPlan:
    base: dict[str, Any] = {
        "goals": [item("goal", ["S1"])],
        "activities": [item("activity", ["S9"])],
        "accommodations": [item("accommodation", [])],
        "rationale": item("why", ["P1", "S2"]),
    }
    return SessionPlan.model_validate(base | overrides)


def test_unknown_citations_removed_and_uncited_flagged() -> None:
    checked = check_citations(plan(), VALID)
    assert checked.goals[0].supported and checked.goals[0].citations == ["S1"]
    activity = checked.activities[0]
    assert (activity.supported, activity.citations, activity.dropped_citations) == (
        False,
        [],
        ["S9"],
    )
    assert not checked.accommodations[0].supported
    assert checked.rationale.citations == ["P1", "S2"]
    assert [i.text for i in unsupported_items(checked)] == ["activity", "accommodation"]


def test_inline_markers_move_to_citations() -> None:
    checked = check_citations(
        plan(goals=[item("Use visual timers [S1, S2]. Keep it short [M1]", ["S1", "[P1]"])]),
        VALID,
    )
    goal = checked.goals[0]
    assert goal.text == "Use visual timers. Keep it short"
    assert goal.citations == ["S1", "P1", "S2", "M1"]  # deduplicated, order kept
    assert goal.supported


def test_check_returns_new_object() -> None:
    original = plan()
    check_citations(original, VALID)
    assert original.activities[0].citations == ["S9"]


def test_validation_fields_hidden_from_llm_schema() -> None:
    schema = str(SessionPlan.model_json_schema())
    assert "citations" in schema
    assert "supported" not in schema and "dropped_citations" not in schema
