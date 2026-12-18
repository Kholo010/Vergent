"""Use case: intelligent learner matching on developmental profile, medication and home life.

Ranking is deterministic (hybrid retrieval + learner aggregation). Each match also gets an
explainable structured overlap and the measured effectiveness of their interventions. The LLM
only writes a short cited "why similar / what worked" summary.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from pydantic import BaseModel, ConfigDict

from vergent.config import get_settings
from vergent.data.catalog import Diagnosis, Domain
from vergent.db import repositories as repo
from vergent.generation.context import Context, ContextBuilder, Source
from vergent.generation.llm import LLMClient, generate_cited
from vergent.generation.prompts import MATCHING
from vergent.generation.schemas import MatchExplanation, MatchingNarrative
from vergent.models import LearnerProfile, SearchResult
from vergent.retrieval.filters import SearchFilters
from vergent.retrieval.hybrid import hybrid_search
from vergent.services.progress import InterventionEffect, effect_text, intervention_effects

CANDIDATES_PER_SOURCE = 60  # wide net: matching ranks learners, not individual chunks


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Overlap(_Model):
    shared_diagnoses: list[Diagnosis]
    shared_medications: list[str]
    same_household_type: bool
    same_routine_stability: bool
    shared_intervention_domains: list[Domain]


class SimilarLearner(_Model):
    learner_id: str
    score: float
    overlap: Overlap
    effects: list[InterventionEffect]
    evidence_chunk_ids: list[str]


class MatchingResult(_Model):
    learner_id: str
    matches: list[SimilarLearner]
    narrative: MatchingNarrative | None
    sources: dict[str, Source]
    warnings: list[str]


def profile_query(profile: LearnerProfile, as_of: date) -> str:
    """Natural-language description of a learner, used as the retrieval query."""
    lr, home = profile.learner, profile.home
    meds = ", ".join(m.medication_name for m in profile.medications_on(as_of))
    domains = sorted({i.domain for i in profile.interventions})
    names = ", ".join(i.name for i in profile.interventions)
    return (
        f"Learner with {', '.join(lr.diagnoses)}; {lr.communication_profile}; "
        f"{lr.support_level} support needs; "
        f"{'taking ' + meds if meds else 'no current medication'}; "
        f"{home.household_type.replace('_', ' ')} household with "
        f"{home.routine_stability} routine stability; "
        f"working on {', '.join(domains) or 'general goals'}" + (f" with {names}" if names else "")
    )


def overlap(a: LearnerProfile, b: LearnerProfile, as_of: date) -> Overlap:
    meds_a = {m.medication_name for m in a.medications_on(as_of)}
    meds_b = {m.medication_name for m in b.medications_on(as_of)}
    return Overlap(
        shared_diagnoses=[d for d in a.learner.diagnoses if d in b.learner.diagnoses],
        shared_medications=sorted(meds_a & meds_b),
        same_household_type=a.home.household_type == b.home.household_type,
        same_routine_stability=a.home.routine_stability == b.home.routine_stability,
        shared_intervention_domains=sorted(
            {i.domain for i in a.interventions} & {i.domain for i in b.interventions}
        ),
    )


def overlap_text(a: LearnerProfile, b: LearnerProfile, ov: Overlap) -> str:
    """Computed similarities AND differences, so the LLM never has to compare profiles."""

    def same_or_not(same: bool, label: str, x: str, y: str) -> str:
        x, y = x.replace("_", " "), y.replace("_", " ")
        return f"{label}: same ({x})" if same else f"{label}: different ({x} vs {y})"

    def listed(items: list) -> str:
        return ", ".join(str(i) for i in items) or "none"

    return "\n".join(
        [
            f"Comparison of {a.learner_id} (target) with {b.learner_id}:",
            f"Shared diagnoses: {listed(ov.shared_diagnoses)} "
            f"({a.learner_id}: {listed(a.learner.diagnoses)}; "
            f"{b.learner_id}: {listed(b.learner.diagnoses)}).",
            f"Shared current medications: {listed(ov.shared_medications)}.",
            same_or_not(
                ov.same_household_type,
                "Household type",
                a.home.household_type,
                b.home.household_type,
            )
            + ".",
            same_or_not(
                ov.same_routine_stability,
                "Routine stability",
                a.home.routine_stability,
                b.home.routine_stability,
            )
            + ".",
            same_or_not(
                a.learner.communication_profile == b.learner.communication_profile,
                "Communication profile",
                a.learner.communication_profile,
                b.learner.communication_profile,
            )
            + ".",
            f"Shared intervention domains: {listed(ov.shared_intervention_domains)}.",
        ]
    )


def _explain(
    learner_id: str,
    match_ids: list[str],
    context: Context,
    llm: LLMClient | None,
    warnings: list[str],
) -> MatchingNarrative | None:
    """One cited explanation per match (parallel calls), in match order.

    One call per learner guarantees coverage: asked for a list, the model often returned a
    single entry.
    """

    def explain_one(match_id: str) -> tuple[MatchExplanation | None, list[str]]:
        prompt = MATCHING.format(learner_id=learner_id, match_id=match_id, context=context.text)
        generated = generate_cited(MatchExplanation, prompt, context, llm)
        output = generated.output
        if output is not None and output.learner_id != match_id:
            output = output.model_copy(update={"learner_id": match_id})
        return output, generated.warnings

    with ThreadPoolExecutor(max_workers=min(4, len(match_ids))) as pool:
        results = list(pool.map(explain_one, match_ids))
    for _, call_warnings in results:
        warnings.extend(w for w in call_warnings if w not in warnings)
    explanations = [output for output, _ in results if output is not None]
    if not explanations:
        return None
    if len(explanations) < len(match_ids):
        warnings.append(f"AI summary covers {len(explanations)} of {len(match_ids)} matches.")
    return MatchingNarrative(matches=explanations)


def find_similar_learners(
    learner_id: str,
    *,
    limit: int = 5,
    as_of: date | None = None,
    explain: bool = True,
    search: Callable[..., SearchResult] = hybrid_search,
    llm: LLMClient | None = None,
) -> MatchingResult:
    settings = get_settings()
    as_of = as_of or date.today()
    target = repo.get_profile(learner_id)

    result = search(
        profile_query(target, as_of),
        SearchFilters(exclude_learner_ids=[learner_id]),
        top_k=CANDIDATES_PER_SOURCE,
        top_n=CANDIDATES_PER_SOURCE * 2,  # keep every fused chunk to pick evidence per learner
    )
    warnings = list(result.warnings)
    top = result.learners[:limit]
    profiles = repo.get_profiles([m.learner_id for m in top])
    measures = repo.progress_measures([m.learner_id for m in top], date_to=as_of)
    chunk_by_id = {c.chunk.chunk_id: c for c in result.chunks}

    builder = ContextBuilder(settings.context_budget_tokens)
    builder.add_profile(target, as_of, title=f"Target learner {learner_id}")
    matches: list[SimilarLearner] = []
    for m in top:
        profile = profiles[m.learner_id]
        effects = intervention_effects(
            [x for x in measures if x.learner_id == m.learner_id], profile.interventions
        )
        builder.add_profile(profile, as_of, title=f"Matched learner {m.learner_id}")
        learner_overlap = overlap(target, profile, as_of)
        builder.add_statistic(
            f"Overlap: {learner_id} vs {m.learner_id}",
            overlap_text(target, profile, learner_overlap),
            m.learner_id,
        )
        for e in effects:
            builder.add_statistic(f"{m.learner_id}: {e.name}", effect_text(e), m.learner_id)
        matches.append(
            SimilarLearner(
                learner_id=m.learner_id,
                score=m.score,
                overlap=learner_overlap,
                effects=effects,
                evidence_chunk_ids=m.chunk_ids,
            )
        )
    # Evidence: each match's best chunks, interleaved so every learner is represented.
    for rank in range(settings.learner_top_chunks):
        builder.add_evidence(
            [chunk_by_id[m.chunk_ids[rank]] for m in top if rank < len(m.chunk_ids)]
        )
    context = builder.build()

    narrative = None
    if explain and matches:
        narrative = _explain(learner_id, [m.learner_id for m in matches], context, llm, warnings)
    elif not matches:
        warnings.append("No similar learners found.")

    return MatchingResult(
        learner_id=learner_id,
        matches=matches,
        narrative=narrative,
        sources=context.sources,
        warnings=warnings,
    )
