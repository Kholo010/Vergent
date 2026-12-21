"""Run the real create_agent loop with a deterministic OpenAI transport, no network calls."""

import json
import re
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from tests.test_context import PROFILE
from vergent.agent import Claim, Draft, Turn, ask, six_months_before
from vergent.db import repositories as repo
from vergent.generation.context import Source
from vergent.models import RawSeed
from vergent.retrieval import hybrid
from vergent.retrieval.keyword import keyword_search
from vergent.services.planning import FOCUS_QUESTION

ARGS = {
    "match_learners": {"limit": 2},
    "analyse_progress": {"domain": None, "date_from": None, "date_to": "2026-12-18"},
    "plan_session": {"goal": "calm transitions"},
}


def scripted_model(
    calls: list[str],
    *,
    repeat: bool = False,
    prompts: list[list[str]] | None = None,
    profiles: list[str] | None = None,
) -> ChatOpenAI:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        users = [m for m in body["messages"] if m["role"] == "user"]
        context = [m["content"] for m in users if m.get("name") == "learner_context"]
        assert len(context) == 1 and context[0].startswith("[P1] Profile of ")
        if profiles is not None:
            profiles.extend(context)
        if prompts is not None:
            prompts.append([m["content"] for m in users if m.get("name") != "learner_context"])
        assert {t["function"]["name"] for t in body["tools"]} == set(ARGS)
        assert body["response_format"]["type"] == "json_schema"
        results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        if not calls or results or any(m["content"] == FOCUS_QUESTION for m in body["messages"]):
            assert body.get("tool_choice", "auto") == "auto"
        elif not repeat:
            assert body["tool_choice"] == "required"
        assert body["parallel_tool_calls"] is False
        message: dict = {"role": "assistant", "content": None}
        if len(results) < len(calls) or repeat:
            # Model normal sequential calls and a malformed oversized batch separately.
            requested = calls if len(calls) > 3 or repeat else [calls[len(results)]]
            message["tool_calls"] = [
                {
                    "id": f"call_{len(results)}_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(ARGS[name])},
                }
                for i, name in enumerate(requested)
            ]
        elif not calls:
            message["content"] = json.dumps(
                {
                    "claims": [{"text": "Profile fact", "citations": ["P1"]}],
                    "insufficient_evidence": False,
                }
            )
        else:
            labels = [re.findall(r"\[([PMS]\d+)\]", text) for text in results]
            message["content"] = json.dumps(
                {
                    "claims": [
                        {"text": "Supported finding", "citations": [ids[-1]]}
                        for ids in labels
                        if ids
                    ]
                    + [{"text": "Invented finding", "citations": ["Z99"]}],
                    "insufficient_evidence": False,
                }
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                    }
                ],
            },
        )

    return ChatOpenAI(
        model="gpt-4o-mini",
        api_key="test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )


@pytest.mark.db
@pytest.mark.parametrize(
    ("prompt", "calls"),
    [
        ("Who has similar needs?", ["match_learners"]),
        ("How have scores changed?", ["analyse_progress"]),
        ("Plan a session for calm transitions.", ["plan_session"]),
        ("Compare peers, review progress and plan a session for calm transitions.", list(ARGS)),
    ],
)
def test_agent_dispatch(prompt: str, calls: list[str], seeded: RawSeed, monkeypatch):
    monkeypatch.setattr(hybrid, "DEFAULT_SOURCES", {"keyword": keyword_search})
    learner = seeded.learners[0].learner_id
    prompts: list[list[str]] = []
    result = ask(prompt, learner, model=scripted_model(calls, prompts=prompts))
    assert prompts[0] == [prompt]
    assert result.tools_executed == calls, result
    assert not result.insufficient_evidence, result
    assert len({s.label for s in result.citations}) == len(calls)
    assert all(s.chunk_id for s in result.citations)
    rows = repo.fetch_chunks_by_ids([s.chunk_id for s in result.citations if s.chunk_id])
    for name, source in zip(calls, result.citations, strict=True):
        assert source.chunk_id
        row = rows[source.chunk_id]
        assert (source.learner_id, source.text, source.record_date) == (
            row.learner_id,
            row.text,
            row.record_date,
        )
        assert (source.learner_id != learner) == (name == "match_learners")
    assert "Invented" not in result.answer
    assert "Z99" not in result.answer
    assert any("invalid citations" in s for s in result.limitations)


def test_tool_limit_blocks_oversized_batch(monkeypatch):
    monkeypatch.setattr(repo, "get_profile", lambda learner_id: PROFILE)
    result = ask("Review progress", "L-001", model=scripted_model(["analyse_progress"] * 4))
    assert not result.tools_executed and result.insufficient_evidence
    assert any("limit" in s for s in result.limitations)


def test_scope_is_mandatory():
    with pytest.raises(ValidationError):
        ask("Plan a session", "")
    assert not ask("Analyse L-002", "L-001").tools_executed


def test_citations_must_resolve_in_this_turn():
    turn = Turn("L-001")
    source = Source(label="P1", kind="profile", title="Profile", text="Source", learner_id="L-001")
    turn.evidence("plan_session", {"P1": source}, [])
    draft = Draft(
        claims=[
            Claim(text="Verified", citations=["P1"]),
            Claim(text="Uncited", citations=[]),
            Claim(text="Mixed", citations=["P1", "S99"]),
            Claim(text="Injected [Z9]", citations=["P1"]),
        ],
        insufficient_evidence=False,
    )
    assert turn.finish(draft).answer == "Verified [P1]"
    assert Turn("L-001").finish(draft).insufficient_evidence
    assert not turn.finish(draft.model_copy(update={"insufficient_evidence": True})).citations


@pytest.mark.db
def test_sequential_calls_stop_at_limit(seeded, monkeypatch):
    monkeypatch.setattr(hybrid, "DEFAULT_SOURCES", {"keyword": keyword_search})
    result = ask(
        "Keep looking for calm transitions",
        seeded.learners[0].learner_id,
        model=scripted_model(["plan_session"], repeat=True),
    )
    assert result.tools_executed == ["plan_session"] * 3
    assert result.insufficient_evidence and not result.citations
    assert any("limit" in s for s in result.limitations)


@pytest.mark.db
def test_empty_period_withholds_profile_only_answer(seeded, monkeypatch):
    monkeypatch.setattr(hybrid, "DEFAULT_SOURCES", {"keyword": keyword_search})
    monkeypatch.setitem(ARGS["analyse_progress"], "date_to", "2000-01-01")
    result = ask(
        "How was progress before 2000?",
        seeded.learners[0].learner_id,
        model=scripted_model(["analyse_progress"]),
    )
    assert result.tools_executed == ["analyse_progress"]
    assert result.insufficient_evidence and not result.citations
    assert any("No progress measures" in s for s in result.limitations)


@pytest.mark.db
def test_followup_uses_recent_intent_and_fresh_evidence(seeded, monkeypatch):
    monkeypatch.setattr(hybrid, "DEFAULT_SOURCES", {"keyword": keyword_search})
    prompts: list[list[str]] = []
    history = [(f"question {n}", "Earlier answer [S99]") for n in range(6)]
    history[-1] = ("Review calm transitions", "Earlier answer [S99]")
    result = ask(
        "Plan the next session around that.",
        seeded.learners[0].learner_id,
        history=history,
        model=scripted_model(["plan_session"], prompts=prompts),
    )
    assert prompts[0] == [q for q, _ in history[-4:]] + ["Plan the next session around that."]
    assert result.citations and all(s.label != "S99" for s in result.citations)


@pytest.mark.parametrize(
    ("end", "start"),
    [
        (date(2026, 12, 20), date(2026, 6, 20)),
        (date(2026, 1, 31), date(2025, 7, 31)),
        (date(2026, 8, 31), date(2026, 2, 28)),
        (date(2024, 8, 31), date(2024, 2, 29)),
    ],
)
def test_six_calendar_months(end, start):
    assert six_months_before(end) == start


@pytest.mark.parametrize("has_measures", [True, False])
def test_default_progress_period_in_tool_and_response(monkeypatch, has_measures):
    turn = Turn("L-001")
    turn.today = date(2026, 12, 20)
    source = Source(label="M1", kind="statistic", title="Trend", text="Trend data")

    def analyse(learner_id, **kwargs):
        assert kwargs["date_from"] == date(2026, 6, 20)
        assert kwargs["date_to"] == turn.today
        return SimpleNamespace(
            measures=[1] if has_measures else [], sources={"M1": source}, warnings=[]
        )

    monkeypatch.setattr("vergent.services.progress.analyse_progress", analyse)
    tool = next(t for t in turn.tools() if t.name == "analyse_progress")
    assert "2026-06-20 to 2026-12-20" in tool.invoke({})
    result = turn.finish(
        Draft(claims=[Claim(text="Finding", citations=["M1"])], insufficient_evidence=False)
    )
    assert "past 6 months (2026-06-20 to 2026-12-20)" in result.answer
    if has_measures:
        assert "I analysed progress" in result.answer
        assert "Finding [M1]" in result.answer
    else:
        assert result.insufficient_evidence and not result.citations
        assert "No progress measurements" in result.answer


@pytest.mark.parametrize(
    "start,end",
    [
        (date(2026, 3, 1), None),
        (None, date(2026, 7, 1)),
        (date(2026, 3, 1), date(2026, 7, 1)),
    ],
)
def test_progress_preserves_requested_dates(monkeypatch, start, end):
    turn = Turn("L-001")
    turn.today = date(2026, 12, 20)

    def analyse(learner_id, **kwargs):
        assert kwargs["date_from"] == start
        assert kwargs["date_to"] == (end or turn.today)
        return SimpleNamespace(measures=[], sources={}, warnings=[])

    monkeypatch.setattr("vergent.services.progress.analyse_progress", analyse)
    tool = next(t for t in turn.tools() if t.name == "analyse_progress")
    tool.invoke({"date_from": start, "date_to": end})
    assert "past 6 months" not in turn.finish(None).answer


def test_api_failure_is_distinct_from_missing_evidence(monkeypatch):
    from vergent.config import MissingSettingError

    def missing_key():
        raise MissingSettingError("OPENAI_API_KEY is not set.")

    monkeypatch.setattr("vergent.agent.chat_model", missing_key)
    result = ask("Review progress", "L-001")
    assert "insufficient" not in result.answer.lower()
    assert result.limitations == ["OPENAI_API_KEY is not set."]
    assert not result.tools_executed and not result.citations


@pytest.mark.db
def test_selected_profile_is_available_without_tool_calls(seeded):
    from vergent.generation.context import profile_text

    profiles: list[str] = []
    model = scripted_model([], profiles=profiles)
    for learner in seeded.learners[:2]:
        learner_id = learner.learner_id
        result = ask("What are their communication needs?", learner_id, model=model)
        expected = profile_text(repo.get_profile(learner_id), date.today())
        assert profiles[-1] == f"[P1] Profile of {learner_id}\n{expected}"
        assert result.answer == "Profile fact [P1]"
        assert not result.tools_executed
        assert result.citations[0].learner_id == learner_id
        assert result.citations[0].text == expected
    assert len(profiles) == 2 and profiles[0] != profiles[1]


def test_unknown_profile_stops_before_model(monkeypatch):
    def missing(learner_id):
        raise repo.LearnerNotFoundError("unknown learner")

    monkeypatch.setattr(repo, "get_profile", missing)
    profiles: list[str] = []
    result = ask("Tell me about them", "L-999", model=scripted_model([], profiles=profiles))
    assert not profiles and not result.citations
    assert result.limitations == ["unknown learner"]


def test_profile_cannot_substitute_for_missing_progress(monkeypatch):
    monkeypatch.setattr(repo, "get_profile", lambda learner_id: PROFILE)
    turn = Turn("L-001")
    turn.learner_context()
    turn.tools_executed.append("analyse_progress")
    turn.evidence("analyse_progress", {}, [])
    result = turn.finish(
        Draft(
            claims=[Claim(text="Invented progress", citations=["P1"])],
            insufficient_evidence=False,
        )
    )
    assert result.insufficient_evidence and not result.citations
    assert "Invented" not in result.answer


@pytest.mark.parametrize(
    "prompt",
    [
        "Plan a session",
        "Plan a 30-minute therapy session for L-001.",
        "Analyse progress and plan the next session.",
        "Please create a session plan.",
    ],
)
def test_missing_focus_asks_before_loading_records(prompt, monkeypatch):
    monkeypatch.setattr(repo, "get_profile", lambda _: pytest.fail("Unexpected profile lookup"))
    result = ask(prompt, "L-001")
    assert result.answer == FOCUS_QUESTION
    assert not result.insufficient_evidence
    assert not result.tools_executed and not result.citations and not result.limitations


@pytest.mark.parametrize("goal", [None, "", "30 minutes", "invented focus"])
def test_agent_rejects_missing_or_invented_focus(goal, monkeypatch):
    monkeypatch.setattr(repo, "get_profile", lambda _: PROFILE)
    monkeypatch.setitem(ARGS["plan_session"], "goal", goal)
    result = ask(
        "Could you plan something for 30 minutes?", "L-001", model=scripted_model(["plan_session"])
    )
    assert result.answer == FOCUS_QUESTION
    assert not result.tools_executed and not result.insufficient_evidence


@pytest.mark.db
@pytest.mark.parametrize("focus", ["speech therapy", "occupational therapy", "calm transitions"])
def test_focus_reply_resumes_combined_request(focus, seeded, monkeypatch):
    monkeypatch.setattr(hybrid, "DEFAULT_SOURCES", {"keyword": keyword_search})
    monkeypatch.setitem(ARGS["plan_session"], "goal", focus)
    learner = seeded.learners[0].learner_id
    original = "Review progress and plan a 30-minute session."
    clarification = ask(original, learner)
    prompts = []
    calls = ["analyse_progress", "plan_session"]
    result = ask(
        focus,
        learner,
        history=[(original, clarification.answer)],
        model=scripted_model(calls, prompts=prompts),
    )
    assert prompts[0] == [original, focus]
    assert result.tools_executed == calls
    assert result.citations
