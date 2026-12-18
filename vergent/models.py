"""Pydantic domain models. Every boundary (seed -> DB -> chunks -> Pinecone) passes these."""

from collections import Counter
from datetime import date
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from vergent.data.catalog import (
    Diagnosis,
    Domain,
    HouseholdType,
    RecordType,
    RoutineStability,
    SupportLevel,
)

LearnerId = Annotated[str, StringConstraints(pattern=r"^L-\d{3}$")]
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ChunkId = Annotated[str, StringConstraints(pattern=r"^rec\d+-c\d+$")]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _check_date_order(start: date, end: date | None) -> None:
    if end is not None and end < start:
        raise ValueError(f"end_date {end} is before start_date {start}")


# --- Core domain -----------------------------------------------------------------------------


class Learner(_Model):
    learner_id: LearnerId
    birth_year: int = Field(ge=2005, le=2022)
    diagnoses: list[Diagnosis] = Field(min_length=1)
    support_level: SupportLevel
    communication_profile: NonEmptyStr


class Medication(_Model):
    learner_id: LearnerId
    medication_name: NonEmptyStr
    dosage: NonEmptyStr
    start_date: date
    end_date: date | None = None

    @model_validator(mode="after")
    def _dates(self) -> Self:
        _check_date_order(self.start_date, self.end_date)
        return self

    def active_on(self, day: date) -> bool:
        return self.start_date <= day and (self.end_date is None or day <= self.end_date)


class HomeEnvironment(_Model):
    learner_id: LearnerId
    household_type: HouseholdType
    home_languages: list[NonEmptyStr] = Field(min_length=1)
    siblings: int = Field(ge=0, le=10)
    routine_stability: RoutineStability
    notes: NonEmptyStr


class Record(_Model):
    record_id: int = Field(ge=1)
    learner_id: LearnerId
    record_type: RecordType
    record_date: date
    title: NonEmptyStr
    body: NonEmptyStr


class Intervention(_Model):
    intervention_id: int = Field(ge=1)
    learner_id: LearnerId
    name: NonEmptyStr
    domain: Domain
    start_date: date
    end_date: date | None = None

    @model_validator(mode="after")
    def _dates(self) -> Self:
        _check_date_order(self.start_date, self.end_date)
        return self


class ProgressMeasure(_Model):
    learner_id: LearnerId
    intervention_id: int | None = None
    domain: Domain
    measure: NonEmptyStr
    score: float = Field(ge=0, le=100)
    measured_at: date


class LearnerProfile(_Model):
    """Everything structured we know about one learner (read from Postgres)."""

    learner: Learner
    home: HomeEnvironment
    medications: list[Medication]
    interventions: list[Intervention]

    @property
    def learner_id(self) -> str:
        return self.learner.learner_id

    def medications_on(self, day: date) -> list[Medication]:
        return [m for m in self.medications if m.active_on(day)]

    def interventions_on(self, day: date) -> list[Intervention]:
        return [
            i
            for i in self.interventions
            if i.start_date <= day and (i.end_date is None or day <= i.end_date)
        ]


# --- Seed containers -------------------------------------------------------------------------


class SeedData(_Model):
    """A complete, internally consistent dataset ready to load (text already redacted)."""

    learners: list[Learner]
    medications: list[Medication]
    home_environments: list[HomeEnvironment]
    records: list[Record]
    interventions: list[Intervention]
    progress_measures: list[ProgressMeasure]

    @model_validator(mode="after")
    def _referential_integrity(self) -> Self:
        ids = [learner.learner_id for learner in self.learners]
        if dupes := [i for i, n in Counter(ids).items() if n > 1]:
            raise ValueError(f"duplicate learner_ids: {dupes}")
        known = set(ids)
        children = [
            *self.medications,
            *self.home_environments,
            *self.records,
            *self.interventions,
            *self.progress_measures,
        ]
        if unknown := {c.learner_id for c in children} - known:
            raise ValueError(f"unknown learner_ids referenced: {sorted(unknown)}")
        homes = Counter(h.learner_id for h in self.home_environments)
        if missing := [i for i in ids if homes[i] != 1]:
            raise ValueError(f"learners without exactly one home environment: {missing}")
        if len({r.record_id for r in self.records}) != len(self.records):
            raise ValueError("duplicate record_ids")
        intervention_ids = {i.intervention_id for i in self.interventions}
        if len(intervention_ids) != len(self.interventions):
            raise ValueError("duplicate intervention_ids")
        dangling = {
            p.intervention_id
            for p in self.progress_measures
            if p.intervention_id is not None and p.intervention_id not in intervention_ids
        }
        if dangling:
            raise ValueError(f"progress measures reference unknown interventions: {dangling}")
        return self


class RawSeed(SeedData):
    """Generator output *before* redaction. Holds identities: never persist this."""

    identity_map: dict[NonEmptyStr, LearnerId]  # learner full name -> pseudonymous id
    guardian_names: list[NonEmptyStr]


# --- Ingestion -------------------------------------------------------------------------------


class RedactionResult(_Model):
    text: str
    counts: dict[str, int]


class IndexableRecord(_Model):
    """A record joined with the learner metadata that gets denormalised onto its chunks."""

    record_id: int = Field(ge=1)
    learner_id: LearnerId
    record_type: RecordType
    record_date: date
    title: NonEmptyStr
    body: NonEmptyStr
    diagnoses: list[Diagnosis]
    medications: list[NonEmptyStr]
    household_type: HouseholdType


class ChunkRow(_Model):
    chunk_id: ChunkId
    record_id: int = Field(ge=1)
    learner_id: LearnerId
    chunk_index: int = Field(ge=0)
    text: NonEmptyStr
    record_type: RecordType
    record_date: date
    diagnoses: list[Diagnosis]
    medications: list[NonEmptyStr]
    household_type: HouseholdType


class PineconeMetadata(_Model):
    """The only metadata allowed into Pinecone. `extra="forbid"` enforces the whitelist."""

    learner_id: LearnerId
    record_type: RecordType
    record_date: int = Field(ge=19000101, le=21001231, description="YYYYMMDD")
    diagnoses: list[Diagnosis] = Field(default_factory=list)
    medications: list[NonEmptyStr] = Field(default_factory=list)
    household_type: HouseholdType

    @field_validator("record_date", mode="before")
    @classmethod
    def _date_to_int(cls, value: Any) -> Any:
        if isinstance(value, date):
            return int(value.strftime("%Y%m%d"))
        return value

    def to_pinecone(self) -> dict[str, Any]:
        """Serialise for upsert. Empty lists are dropped; filters treat absent as no match."""
        return self.model_dump(mode="json", exclude_defaults=True)


# --- Retrieval -------------------------------------------------------------------------------


class FusedHit(_Model):
    """A chunk after Reciprocal Rank Fusion, with its 1-based rank in each source."""

    chunk_id: ChunkId
    score: float = Field(ge=0)
    ranks: dict[str, int]  # source name -> 1-based rank, e.g. {"semantic": 3, "keyword": 1}


class RetrievedChunk(_Model):
    chunk: ChunkRow
    score: float = Field(ge=0)
    semantic_rank: int | None = None
    keyword_rank: int | None = None


class LearnerMatch(_Model):
    learner_id: LearnerId
    score: float = Field(ge=0)  # sum of the learner's top chunk RRF scores
    chunk_ids: list[ChunkId]  # the chunks that contributed, best first
    hits: int = Field(ge=1)  # all fused chunks for this learner


class SearchResult(_Model):
    query: str
    chunks: list[RetrievedChunk]  # fused, cut to top_n
    learners: list[LearnerMatch]  # aggregated over *all* fused candidates
    sources: dict[str, int]  # source name -> number of candidates it returned
    warnings: list[str] = Field(default_factory=list)  # e.g. a source that failed
