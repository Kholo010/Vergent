"""Use case: developmental progress and intervention effectiveness analysis.

All numbers are computed here with pandas. The LLM only interprets them, citing the ``M``
statistic blocks and the ``S`` evidence chunks.
"""

from collections.abc import Callable, Sequence
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from vergent.config import get_settings
from vergent.data.catalog import Domain
from vergent.db import repositories as repo
from vergent.generation.context import ContextBuilder, Source
from vergent.generation.llm import LLMClient, generate_cited
from vergent.generation.prompts import PROGRESS
from vergent.generation.schemas import ProgressNarrative
from vergent.models import Intervention, ProgressMeasure, SearchResult
from vergent.retrieval.hybrid import hybrid_search
from vergent.services.rag import retrieve

# A before/during difference smaller than this (on a 0-100 scale) is treated as noise.
EFFECT_THRESHOLD = 5.0
MIN_BASELINE = 1
MIN_DURING = 2

Verdict = Literal["improved", "no clear change", "declined", "insufficient data"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DomainTrend(_Model):
    learner_id: str
    domain: Domain
    measure: str
    first_date: date
    last_date: date
    first_score: float
    last_score: float
    change: float
    slope_per_month: float | None  # least-squares slope; None with fewer than 2 points
    n: int


class InterventionEffect(_Model):
    learner_id: str
    intervention_id: int
    name: str
    domain: Domain
    start_date: date
    end_date: date | None
    baseline_mean: float | None  # same domain, measured before the intervention started
    during_mean: float | None  # measures linked to the intervention
    delta: float | None
    n_baseline: int
    n_during: int
    verdict: Verdict


class ProgressResult(_Model):
    learner_id: str
    measures: list[ProgressMeasure]  # the data analysed, for charts and table views
    trends: list[DomainTrend]
    effects: list[InterventionEffect]
    narrative: ProgressNarrative | None
    sources: dict[str, Source]
    warnings: list[str]


def _frame(measures: Sequence[ProgressMeasure]) -> pd.DataFrame:
    columns = list(ProgressMeasure.model_fields)
    df = pd.DataFrame([m.model_dump() for m in measures], columns=columns)
    df["measured_at"] = pd.to_datetime(df["measured_at"])
    return df.sort_values(["learner_id", "domain", "measured_at"])


def domain_trends(measures: Sequence[ProgressMeasure]) -> list[DomainTrend]:
    """First/last score, change and monthly slope per learner and domain."""
    if not measures:
        return []
    trends = []
    for _, g in _frame(measures).groupby(["learner_id", "domain"]):
        learner_id, domain = g["learner_id"].iloc[0], g["domain"].iloc[0]
        months = (g["measured_at"] - g["measured_at"].iloc[0]).dt.days / 30.44
        slope = (
            float(np.polyfit(months, g["score"], 1)[0])
            if len(g) >= 2 and months.nunique() > 1
            else None
        )
        trends.append(
            DomainTrend(
                learner_id=str(learner_id),
                domain=Domain(domain),
                measure=str(g["measure"].iloc[0]),
                first_date=g["measured_at"].iloc[0].date(),
                last_date=g["measured_at"].iloc[-1].date(),
                first_score=float(g["score"].iloc[0]),
                last_score=float(g["score"].iloc[-1]),
                change=round(float(g["score"].iloc[-1] - g["score"].iloc[0]), 1),
                slope_per_month=round(slope, 2) if slope is not None else None,
                n=len(g),
            )
        )
    return trends


def _verdict(delta: float | None, n_baseline: int, n_during: int) -> Verdict:
    if delta is None or n_baseline < MIN_BASELINE or n_during < MIN_DURING:
        return "insufficient data"
    if delta >= EFFECT_THRESHOLD:
        return "improved"
    if delta <= -EFFECT_THRESHOLD:
        return "declined"
    return "no clear change"


def intervention_effects(
    measures: Sequence[ProgressMeasure], interventions: Sequence[Intervention]
) -> list[InterventionEffect]:
    """Descriptive before/during comparison per intervention (not causal evidence)."""
    df = _frame(measures)
    effects = []
    for iv in interventions:
        same = df[(df["learner_id"] == iv.learner_id) & (df["domain"] == iv.domain)]
        baseline = same[same["measured_at"] < pd.Timestamp(iv.start_date)]["score"]
        during = same[same["intervention_id"] == iv.intervention_id]["score"]
        b = round(float(baseline.mean()), 1) if len(baseline) else None
        d = round(float(during.mean()), 1) if len(during) else None
        delta = round(d - b, 1) if b is not None and d is not None else None
        effects.append(
            InterventionEffect(
                learner_id=iv.learner_id,
                intervention_id=iv.intervention_id,
                name=iv.name,
                domain=iv.domain,
                start_date=iv.start_date,
                end_date=iv.end_date,
                baseline_mean=b,
                during_mean=d,
                delta=delta,
                n_baseline=len(baseline),
                n_during=len(during),
                verdict=_verdict(delta, len(baseline), len(during)),
            )
        )
    return effects


def trend_text(t: DomainTrend) -> str:
    slope = f"{t.slope_per_month:+.1f} points/month" if t.slope_per_month is not None else "n/a"
    return (
        f"{t.measure} ({t.domain}): {t.first_score:.0f} on {t.first_date} -> "
        f"{t.last_score:.0f} on {t.last_date} (change {t.change:+.1f}, trend {slope}, "
        f"{t.n} measurements)"
    )


def effect_text(e: InterventionEffect) -> str:
    period = f"from {e.start_date}" + (f" to {e.end_date}" if e.end_date else ", ongoing")
    if e.baseline_mean is None or e.during_mean is None:
        numbers = f"baseline n={e.n_baseline}, during n={e.n_during}"
    else:
        numbers = (
            f"mean score {e.baseline_mean:.1f} before (n={e.n_baseline}) vs "
            f"{e.during_mean:.1f} during (n={e.n_during}), difference {e.delta:+.1f}"
        )
    return f"{e.name} ({e.domain}, {period}): {numbers}. Verdict: {e.verdict}."


def analyse_progress(
    learner_id: str,
    *,
    domain: Domain | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    as_of: date | None = None,
    explain: bool = True,
    retrieve_evidence: bool = False,
    search: Callable[..., SearchResult] = hybrid_search,
    llm: LLMClient | None = None,
) -> ProgressResult:
    settings = get_settings()
    as_of = as_of or date_to or date.today()
    profile = repo.get_profile(learner_id)
    measures = repo.progress_measures([learner_id], date_from, date_to)
    if domain:
        measures = [m for m in measures if m.domain == domain]
    interventions = [i for i in profile.interventions if domain is None or i.domain == domain]
    trends = domain_trends(measures)
    effects = intervention_effects(measures, interventions)
    warnings: list[str] = []
    if not measures:
        warnings.append("No progress measures in the selected period.")

    builder = ContextBuilder(settings.context_budget_tokens)
    builder.add_profile(profile, as_of)
    for t in trends:
        builder.add_statistic(f"Trend: {t.measure}", trend_text(t), learner_id)
    for e in effects:
        builder.add_statistic(f"Intervention: {e.name}", effect_text(e), learner_id)

    narrative = None
    if explain or retrieve_evidence:
        terms = {m.measure for m in measures} | {i.name for i in interventions}
        query = f"progress and development in {', '.join(sorted(terms)) or 'all areas'}"
        result = retrieve(
            query,
            learner_id,
            date_from=date_from,
            date_to=date_to or as_of,
            search=search,
        )
        warnings.extend(result.warnings)
        builder.add_evidence(result.chunks)
    context = builder.build()

    if explain:
        scope = f" in the {domain} domain" if domain else ""
        if date_from or date_to:
            scope += f" between {date_from or 'the start'} and {date_to or 'now'}"
        generated = generate_cited(
            ProgressNarrative,
            PROGRESS.format(learner_id=learner_id, scope=scope, context=context.text),
            context,
            llm,
        )
        narrative = generated.output
        warnings.extend(generated.warnings)

    return ProgressResult(
        learner_id=learner_id,
        measures=measures,
        trends=trends,
        effects=effects,
        narrative=narrative,
        sources=context.sources,
        warnings=warnings,
    )
