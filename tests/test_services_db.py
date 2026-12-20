"""Services end to end against the test DB, with keyword-only search and a fake LLM."""

from datetime import date
from functools import partial

import pytest

from vergent.config import MissingSettingError
from vergent.db.repositories import LearnerNotFoundError, get_profile
from vergent.generation.prompts import SYSTEM
from vergent.generation.schemas import (
    CitedItem,
    MatchExplanation,
    ProgressNarrative,
    SessionPlan,
)
from vergent.models import RawSeed
from vergent.retrieval.hybrid import hybrid_search
from vergent.retrieval.keyword import keyword_search
from vergent.services.matching import find_similar_learners
from vergent.services.planning import plan_session
from vergent.services.progress import analyse_progress

pytestmark = pytest.mark.db
AS_OF = date(2026, 12, 18)
SEARCH = partial(hybrid_search, sources={"keyword": keyword_search})  # no API keys needed


def cited(*labels: str) -> list[CitedItem]:
    return [CitedItem(text="claim", citations=list(labels))]


class FakeLLM:
    """Cites P1, S1 and a bogus label, so validation has something to remove."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[type, str]] = []
        self.error = error

    def generate(self, output_cls, system, user):
        assert system == SYSTEM
        self.calls.append((output_cls, user))
        if self.error:
            raise self.error
        if output_cls is SessionPlan:
            return SessionPlan(
                goals=cited("P1", "S1"),
                activities=cited("Z9"),
                accommodations=cited("M1"),
                rationale=cited("P1")[0],
            )
        if output_cls is MatchExplanation:
            return MatchExplanation(learner_id="L-999", why_similar=cited("M1"), what_worked=[])
        if output_cls is ProgressNarrative:
            return ProgressNarrative(
                overview=cited("M1"), intervention_findings=cited("M2"), discussion_points=[]
            )
        raise AssertionError(output_cls)


@pytest.fixture
def learner(seeded: RawSeed) -> str:
    return seeded.learners[0].learner_id


def test_plan_session(learner: str) -> None:
    llm = FakeLLM()
    result = plan_session(learner, "calm transitions", as_of=AS_OF, search=SEARCH, llm=llm)
    assert result.plan is not None
    assert result.plan.goals[0].citations == ["P1", "S1"]
    assert not result.plan.activities[0].supported  # bogus Z9 removed
    assert result.sources["P1"].learner_id == learner
    evidence = [s for s in result.sources.values() if s.kind == "evidence"]
    assert evidence and all(s.learner_id == learner for s in evidence)
    assert any(s.kind == "statistic" for s in result.sources.values())
    assert "calm transitions" in llm.calls[0][1]
    assert any("unsupported" in w for w in result.warnings)


def test_plan_session_validation(seeded: RawSeed) -> None:
    with pytest.raises(ValueError):
        plan_session("L-001", "  ", search=SEARCH, llm=FakeLLM())
    with pytest.raises(LearnerNotFoundError):
        plan_session("L-999", "goal", search=SEARCH, llm=FakeLLM())


def test_find_similar_learners(learner: str) -> None:
    llm = FakeLLM()
    result = find_similar_learners(learner, limit=3, as_of=AS_OF, search=SEARCH, llm=llm)
    ids = [m.learner_id for m in result.matches]
    assert 0 < len(ids) <= 3 and learner not in ids
    # one LLM call per match; the returned id is forced to the asked learner
    assert len(llm.calls) == len(ids)
    assert result.narrative is not None
    assert [x.learner_id for x in result.narrative.matches] == ids
    # overlap is computed from the profiles, not the LLM
    target, first = get_profile(learner), get_profile(ids[0])
    expected = [d for d in target.learner.diagnoses if d in first.learner.diagnoses]
    assert result.matches[0].overlap.shared_diagnoses == expected
    overlap_blocks = [s for s in result.sources.values() if s.title.startswith("Overlap:")]
    assert len(overlap_blocks) == len(ids)


def test_matching_without_explanation_makes_no_llm_calls(learner: str) -> None:
    llm = FakeLLM()
    result = find_similar_learners(learner, explain=False, as_of=AS_OF, search=SEARCH, llm=llm)
    assert result.matches and result.narrative is None and llm.calls == []


def test_analyse_progress(learner: str, seeded: RawSeed) -> None:
    result = analyse_progress(learner, as_of=AS_OF, search=SEARCH, llm=FakeLLM())
    domains = {i.domain for i in seeded.interventions if i.learner_id == learner}
    assert {t.domain for t in result.trends} == domains
    assert len(result.effects) == len(domains)  # one intervention per domain in the seed
    assert result.narrative is not None and result.narrative.overview[0].supported
    assert result.sources["M1"].kind == "statistic"


def test_progress_domain_and_date_filters(learner: str, seeded: RawSeed) -> None:
    domain = next(i.domain for i in seeded.interventions if i.learner_id == learner)
    result = analyse_progress(
        learner,
        domain=domain,
        date_from=date(2026, 6, 1),
        date_to=date(2026, 9, 30),
        explain=False,
        search=SEARCH,
    )
    assert {t.domain for t in result.trends} == {domain}
    assert all(
        date(2026, 6, 1) <= t.first_date <= t.last_date <= date(2026, 9, 30) for t in result.trends
    )
    assert result.narrative is None


def test_llm_failure_keeps_deterministic_results(learner: str) -> None:
    llm = FakeLLM(error=MissingSettingError("OPENAI_API_KEY is not set."))
    result = analyse_progress(learner, as_of=AS_OF, search=SEARCH, llm=llm)
    assert result.narrative is None and result.trends and result.effects
    assert "AI narrative unavailable: OPENAI_API_KEY is not set." in result.warnings
