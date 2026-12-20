"""Token-budgeted prompt context with citable, labelled blocks.

Labels: ``P1..`` learner profiles and ``M1..`` computed statistics (always included, facts
from Postgres/pandas), ``S1..`` retrieved evidence chunks (added best-first until the budget
is used, so the lowest-scoring chunks are dropped first).
"""

from collections.abc import Sequence
from datetime import date
from functools import lru_cache
from typing import Literal

import tiktoken
from pydantic import BaseModel, ConfigDict

from vergent.models import LearnerProfile, RetrievedChunk

SourceKind = Literal["profile", "statistic", "evidence"]
_PREFIX: dict[SourceKind, str] = {"profile": "P", "statistic": "M", "evidence": "S"}
_HEADINGS: dict[SourceKind, str] = {
    "profile": "Learner profiles",
    "statistic": "Computed statistics",
    "evidence": "Evidence from records",
}


class Source(BaseModel):
    """A citable context block. ``source_map`` = ``{label: Source}``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    kind: SourceKind
    title: str
    text: str
    learner_id: str | None = None
    chunk_id: str | None = None
    record_type: str | None = None
    record_date: date | None = None
    score: float | None = None
    semantic_rank: int | None = None
    keyword_rank: int | None = None


class Context(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    sources: dict[str, Source]
    tokens: int
    dropped_chunks: int = 0


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def _render(source: Source) -> str:
    return f"[{source.label}] {source.title}\n{source.text}"


class ContextBuilder:
    def __init__(self, budget_tokens: int) -> None:
        self.budget = budget_tokens
        self._fixed: list[Source] = []
        self._chunks: list[RetrievedChunk] = []
        self._counts: dict[SourceKind, int] = {"profile": 0, "statistic": 0, "evidence": 0}

    def _label(self, kind: SourceKind) -> str:
        self._counts[kind] += 1
        return f"{_PREFIX[kind]}{self._counts[kind]}"

    def add_profile(self, profile: LearnerProfile, as_of: date, title: str = "") -> str:
        label = self._label("profile")
        self._fixed.append(
            Source(
                label=label,
                kind="profile",
                title=title or f"Profile of {profile.learner_id}",
                text=profile_text(profile, as_of),
                learner_id=profile.learner_id,
            )
        )
        return label

    def add_statistic(self, title: str, text: str, learner_id: str | None = None) -> str:
        label = self._label("statistic")
        self._fixed.append(
            Source(label=label, kind="statistic", title=title, text=text, learner_id=learner_id)
        )
        return label

    def add_evidence(self, chunks: Sequence[RetrievedChunk]) -> None:
        """Queue chunks, best first; they are labelled in ``build`` if they fit the budget."""
        self._chunks.extend(chunks)

    def build(self) -> Context:
        sources = list(self._fixed)
        used = count_tokens(_assemble(sources))
        dropped = 0
        for i, rc in enumerate(self._chunks):
            c = rc.chunk
            candidate = Source(
                label=f"S{self._counts['evidence'] + 1}",
                kind="evidence",
                title=f"{c.record_type} · {c.record_date} · {c.learner_id}",
                text=c.text,
                learner_id=c.learner_id,
                chunk_id=c.chunk_id,
                record_type=c.record_type,
                record_date=c.record_date,
                score=rc.score,
                semantic_rank=rc.semantic_rank,
                keyword_rank=rc.keyword_rank,
            )
            cost = count_tokens(_render(candidate)) + 2
            if used + cost > self.budget:
                dropped = len(self._chunks) - i  # remaining chunks are lower-scoring
                break
            self._counts["evidence"] += 1
            sources.append(candidate)
            used += cost
        text = _assemble(sources)
        return Context(
            text=text,
            sources={s.label: s for s in sources},
            tokens=count_tokens(text),
            dropped_chunks=dropped,
        )


def _assemble(sources: Sequence[Source]) -> str:
    parts: list[str] = []
    for kind in ("profile", "statistic", "evidence"):
        blocks = [_render(s) for s in sources if s.kind == kind]
        if blocks:
            parts.append(f"## {_HEADINGS[kind]}\n\n" + "\n\n".join(blocks))
    return "\n\n".join(parts)


def profile_text(profile: LearnerProfile, as_of: date) -> str:
    """Readable profile facts (all from Postgres) as of a given date."""
    lr, home = profile.learner, profile.home
    meds = profile.medications_on(as_of)
    med_text = (
        "; ".join(f"{m.medication_name} {m.dosage} (since {m.start_date})" for m in meds) or "none"
    )
    interventions = (
        "; ".join(
            f"{i.name} ({i.domain}, started {i.start_date}"
            + (f", ended {i.end_date})" if i.end_date and i.end_date < as_of else ", ongoing)")
            for i in profile.interventions
        )
        or "none"
    )
    return "\n".join(
        [
            f"Learner {lr.learner_id}, born {lr.birth_year}. Diagnoses: {', '.join(lr.diagnoses)}.",
            f"Support level: {lr.support_level}. Communication: {lr.communication_profile}.",
            f"Current medication (as of {as_of}): {med_text}.",
            f"Home: {home.household_type.replace('_', ' ')} household, "
            f"{home.siblings} sibling(s), languages {', '.join(home.home_languages)}, "
            f"routine stability {home.routine_stability}.",
            f"Home notes: {home.notes}",
            f"Interventions: {interventions}.",
        ]
    )
