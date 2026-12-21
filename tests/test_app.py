"""End-to-end smoke tests: every Streamlit page runs headless against the test DB, with
keyword-only search and a fake LLM (no API keys needed)."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.test_services_db import FakeLLM
from vergent.config import MissingSettingError
from vergent.generation import llm as llm_module
from vergent.models import RawSeed
from vergent.retrieval import hybrid
from vergent.retrieval.keyword import keyword_search

pytestmark = pytest.mark.db
APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture
def app_env(seeded: RawSeed, monkeypatch: pytest.MonkeyPatch) -> RawSeed:
    monkeypatch.syspath_prepend(str(APP))
    monkeypatch.setattr(hybrid, "DEFAULT_SOURCES", {"keyword": keyword_search})
    monkeypatch.setattr(llm_module, "default_llm", lambda: FakeLLM())
    st.cache_data.clear()
    return seeded


def run_page(name: str) -> AppTest:
    at = AppTest.from_file(str(APP / name), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def text_of(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown) + "\n".join(s.value for s in at.subheader)


def test_home_shows_status(app_env: RawSeed) -> None:
    at = run_page("Home.py")
    assert at.title[0].value == "Vergent"
    assert {m.label: m.value for m in at.metric}["Learners"] == "8"


def test_matching_page(app_env: RawSeed) -> None:
    at = run_page("pages/1_Learner_Matching.py")
    learner = app_env.learners[0].learner_id
    at.selectbox(key="matching_learner").select(learner)
    at.button[0].click().run()
    assert not at.exception, at.exception
    text = text_of(at)
    assert f"Learners similar to {learner}" in text
    assert "What they share" in text and "Why similar" in text
    assert any(link.proto.popover.label == "M1" for link in at.get("popover"))
    assert len(at.dataframe) >= 1  # intervention effects table


def test_planner_page_flags_unsupported_items(app_env: RawSeed) -> None:
    at = run_page("pages/2_Session_Planner.py")
    at.text_area[0].input("calm transitions")
    at.button[0].click().run()
    assert not at.exception, at.exception
    text = text_of(at)
    assert "#### Goals" in text and "#### Rationale" in text
    assert "unsupported: no valid citation" in text  # the fake LLM's bogus Z9 citation
    assert any("unsupported" in w.value for w in at.warning)
    labels = [link.proto.popover.label for link in at.get("popover")]
    assert "Z9" not in labels and "P1" in labels and "M1" in labels


def test_planner_requires_goal_or_therapy_type(app_env: RawSeed) -> None:
    at = run_page("pages/2_Session_Planner.py")
    at.button[0].click().run()
    assert "speech therapy" in at.error[0].value and "occupational therapy" in at.error[0].value
    at.text_area[0].input("Occupational therapy")
    at.button[0].click().run()
    assert not at.error and not at.exception
    assert "Session plan for" in text_of(at)


def test_progress_page(app_env: RawSeed) -> None:
    at = run_page("pages/3_Progress_Analysis.py")
    at.button[0].click().run()
    assert not at.exception, at.exception
    text = text_of(at)
    assert "#### Trends" in text and "Interventions: before vs during" in text
    assert "Overview (AI, cited)" in text
    assert len(at.get("vega_lite_chart")) == 1
    assert any(link.proto.popover.label == "M1" for link in at.get("popover"))


def test_pages_degrade_without_openai(app_env: RawSeed, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_key() -> FakeLLM:
        raise MissingSettingError("OPENAI_API_KEY is not set.")

    monkeypatch.setattr(llm_module, "default_llm", no_key)
    at = run_page("pages/3_Progress_Analysis.py")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert "#### Trends" in text_of(at)  # computed results still shown
    assert any("OPENAI_API_KEY is not set" in w.value for w in at.warning)


def test_chat_scopes_history_and_displays_validated_sources(app_env, monkeypatch):
    from tests.test_agent import scripted_model
    from vergent import agent

    monkeypatch.setattr(agent, "chat_model", lambda: scripted_model(["plan_session"]))
    at = run_page("pages/4_Chat.py")
    at.chat_input[0].set_value("Plan for calm transitions").run()
    assert not at.exception
    assert len(at.chat_message) == 2
    assert any("Supported finding" in t.value for t in at.text)
    assert all("Invented finding" not in t.value for t in at.text)
    assert any(e.label.startswith("Verified sources") for e in at.expander)
    at.selectbox(key="chat_learner").select(app_env.learners[1].learner_id).run()
    assert not at.exception and not at.chat_message


def test_chat_resumes_session_after_clarification(app_env, monkeypatch):
    from tests.test_agent import scripted_model
    from vergent import agent
    from vergent.services.planning import FOCUS_QUESTION

    prompts = []
    monkeypatch.setattr(
        agent, "chat_model", lambda: scripted_model(["plan_session"], prompts=prompts)
    )
    at = run_page("pages/4_Chat.py")
    request = "Plan a 30-minute session."
    at.chat_input[0].set_value(request).run()
    assert any(t.value == FOCUS_QUESTION for t in at.text)
    assert not prompts and not at.warning
    at.chat_input[0].set_value("calm transitions").run()
    assert not at.exception
    assert prompts[0] == [request, "calm transitions"]
    assert any("Supported finding" in t.value for t in at.text)


def test_home_suggestion_opens_chat_once(app_env, monkeypatch):
    from vergent import agent

    calls = []

    def fake_ask(prompt, learner_id, **kwargs):
        calls.append((prompt, learner_id))
        return agent.AgentResponse(answer="Test response", insufficient_evidence=False)

    monkeypatch.setattr(agent, "ask", fake_ask)
    at = run_page("Home.py")
    learner = app_env.learners[1].learner_id
    at.button(key="matching").click().run()
    assert not at.exception and not calls
    at.selectbox(key="home_learner").select(learner).run()
    question = at.text_area[0].value
    assert question and learner in question
    edited = question + " Focus on communication."
    at.text_area[0].input(edited)
    next(button for button in at.button if button.label == "Ask AI").click().run()
    assert not at.exception
    assert calls == [(edited, learner)]
    at.run()
    assert calls == [(edited, learner)]


def test_chat_suggestions_are_editable_and_followups_keep_context(app_env, monkeypatch):
    from vergent import agent

    calls = []

    def fake_ask(prompt, learner_id, *, history):
        calls.append((prompt, history))
        return agent.AgentResponse(answer="First answer", insufficient_evidence=False)

    monkeypatch.setattr(agent, "ask", fake_ask)
    at = run_page("pages/4_Chat.py")
    at.button(key="combined").click().run()
    assert not at.exception and not calls
    assert at.chat_input[0].proto.value == "Analyse progress and plan the next session."
    at.chat_input[0].set_value("Review progress").run()
    at.chat_input[0].set_value("Plan a session").run()
    assert not at.exception
    assert calls == [
        ("Review progress", []),
        ("Plan a session", [("Review progress", "First answer")]),
    ]
    assert len(at.chat_message) == 4


def test_chat_citations_resolve_per_claim_and_turn(app_env, monkeypatch):
    from vergent import agent
    from vergent.generation.context import Source

    def fake_ask(prompt, learner_id, *, history):
        return agent.AgentResponse(
            answer="First claim. [S1, M2]\n\nSecond claim. [S1]",
            citations=[
                Source(
                    label="S1",
                    kind="evidence",
                    title="Note",
                    text=f"Record for {prompt}",
                    learner_id=learner_id,
                    chunk_id="rec4-c0",
                    record_type="session_note",
                ),
                Source(label="M2", kind="statistic", title="Trend", text="Five points"),
            ],
            insufficient_evidence=False,
        )

    monkeypatch.setattr(agent, "ask", fake_ask)
    at = run_page("pages/4_Chat.py")
    for prompt in ("reading", "communication"):
        at.chat_input[0].set_value(prompt).run()
        assert not at.exception
    assert [(link.proto.popover.label, link.text[0].value) for link in at.get("popover")] == [
        ("S1", "Record for reading"),
        ("M2", "Five points"),
        ("S1", "Record for reading"),
        ("S1", "Record for communication"),
        ("M2", "Five points"),
        ("S1", "Record for communication"),
    ]
