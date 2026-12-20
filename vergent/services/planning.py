"""Use case: personalised therapy session planning."""

from collections.abc import Callable
from datetime import date

from pydantic import BaseModel, ConfigDict

from vergent.config import get_settings
from vergent.db import repositories as repo
from vergent.generation.context import ContextBuilder, Source
from vergent.generation.llm import LLMClient, generate_cited
from vergent.generation.prompts import SESSION_PLAN
from vergent.generation.schemas import SessionPlan
from vergent.models import SearchResult
from vergent.retrieval.hybrid import hybrid_search
from vergent.services.progress import effect_text, intervention_effects
from vergent.services.rag import retrieve


class SessionPlanResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    learner_id: str
    goal: str
    plan: SessionPlan | None
    sources: dict[str, Source]
    warnings: list[str]


def plan_session(
    learner_id: str,
    goal: str,
    *,
    as_of: date | None = None,
    draft: bool = True,
    search: Callable[..., SearchResult] = hybrid_search,
    llm: LLMClient | None = None,
) -> SessionPlanResult:
    """Retrieve this learner's records relevant to ``goal`` and draft a cited session plan."""
    goal = goal.strip()
    if not goal:
        raise ValueError("goal must not be empty")
    settings = get_settings()
    as_of = as_of or date.today()
    profile = repo.get_profile(learner_id)

    builder = ContextBuilder(settings.context_budget_tokens)
    builder.add_profile(profile, as_of)
    measures = repo.progress_measures([learner_id], date_to=as_of)
    for effect in intervention_effects(measures, profile.interventions):
        builder.add_statistic(f"Intervention: {effect.name}", effect_text(effect), learner_id)

    result = retrieve(goal, learner_id, date_to=as_of, search=search)
    builder.add_evidence(result.chunks)
    context = builder.build()

    if not draft:
        return SessionPlanResult(
            learner_id=learner_id,
            goal=goal,
            plan=None,
            sources=context.sources,
            warnings=result.warnings,
        )

    generated = generate_cited(
        SessionPlan,
        SESSION_PLAN.format(learner_id=learner_id, goal=goal, context=context.text),
        context,
        llm,
    )
    return SessionPlanResult(
        learner_id=learner_id,
        goal=goal,
        plan=generated.output,
        sources=context.sources,
        warnings=[*result.warnings, *generated.warnings],
    )
