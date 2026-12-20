"""Run the real create_agent loop with a deterministic OpenAI transport, no network calls."""

import json
import re

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from vergent.agent import Claim, Draft, Turn, ask
from vergent.db import repositories as repo
from vergent.generation.context import Source
from vergent.models import RawSeed
from vergent.retrieval import hybrid
from vergent.retrieval.keyword import keyword_search

ARGS = {
    "match_learners": {"limit": 2},
    "analyse_progress": {"domain": None, "date_from": None, "date_to": "2026-12-18"},
    "plan_session": {"goal": "calm transitions"},
}


def scripted_model(
    calls: list[str], *, repeat: bool = False, prompts: list[list[str]] | None = None
) -> ChatOpenAI:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if prompts is not None:
            prompts.append([m["content"] for m in body["messages"] if m["role"] == "user"])
        assert {t["function"]["name"] for t in body["tools"]} == set(ARGS)
        assert body["response_format"]["type"] == "json_schema"
        results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        message: dict = {"role": "assistant", "content": None}
        if not results or repeat:
            message["tool_calls"] = [
                {
                    "id": f"call_{len(results)}_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(ARGS[name])},
                }
                for i, name in enumerate(calls)
            ]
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
        ("Compare peers, review progress and plan a session.", list(ARGS)),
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


def test_tool_limit_blocks_oversized_batch():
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
        "Keep looking",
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
    result = ask(
        "Plan the next session around that.",
        seeded.learners[0].learner_id,
        history=history,
        model=scripted_model(["plan_session"], prompts=prompts),
    )
    assert prompts[0] == [q for q, _ in history[-4:]] + ["Plan the next session around that."]
    assert result.citations and all(s.label != "S99" for s in result.citations)
