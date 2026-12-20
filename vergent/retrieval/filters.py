"""Structured filters, translated identically for Pinecone and PostgreSQL.

Both searches must see exactly the same candidate set, so every filter has one meaning:

- list filters (learner_ids, record_types, diagnoses, medications) match if **any** value matches;
  for the list-valued fields (diagnoses, medications) that means "overlaps"
- exclude_learner_ids removes those learners
- date_from / date_to are inclusive
- different filters are combined with AND
"""

from datetime import date
from typing import Any, LiteralString, Self

from psycopg import sql
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vergent.data.catalog import Diagnosis, HouseholdType, RecordType
from vergent.models import ChunkRow, LearnerId, NonEmptyStr


def _yyyymmdd(day: date) -> int:
    return int(day.strftime("%Y%m%d"))


class SearchFilters(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    learner_ids: list[LearnerId] = Field(default_factory=list)
    exclude_learner_ids: list[LearnerId] = Field(default_factory=list)
    record_types: list[RecordType] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None
    diagnoses: list[Diagnosis] = Field(default_factory=list)
    medications: list[NonEmptyStr] = Field(default_factory=list)
    household_type: HouseholdType | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError(f"date_from {self.date_from} is after date_to {self.date_to}")
        if overlap := set(self.learner_ids) & set(self.exclude_learner_ids):
            raise ValueError(f"learners both included and excluded: {sorted(overlap)}")
        return self

    def matches(self, chunk: ChunkRow) -> bool:
        """Recheck the authoritative row in case a vector's metadata is stale."""
        return (
            (not self.learner_ids or chunk.learner_id in self.learner_ids)
            and chunk.learner_id not in self.exclude_learner_ids
            and (not self.record_types or chunk.record_type in self.record_types)
            and (not self.date_from or chunk.record_date >= self.date_from)
            and (not self.date_to or chunk.record_date <= self.date_to)
            and (not self.diagnoses or not set(self.diagnoses).isdisjoint(chunk.diagnoses))
            and (not self.medications or not set(self.medications).isdisjoint(chunk.medications))
            and (not self.household_type or chunk.household_type == self.household_type)
        )

    def to_pinecone(self) -> dict[str, Any]:
        """Pinecone metadata filter. ``{}`` means no filtering."""
        conditions: list[dict[str, Any]] = []
        if self.learner_ids:
            conditions.append({"learner_id": {"$in": list(self.learner_ids)}})
        if self.exclude_learner_ids:
            conditions.append({"learner_id": {"$nin": list(self.exclude_learner_ids)}})
        if self.record_types:
            conditions.append({"record_type": {"$in": [str(t) for t in self.record_types]}})
        if self.date_from:
            conditions.append({"record_date": {"$gte": _yyyymmdd(self.date_from)}})
        if self.date_to:
            conditions.append({"record_date": {"$lte": _yyyymmdd(self.date_to)}})
        if self.diagnoses:
            conditions.append({"diagnoses": {"$in": [str(d) for d in self.diagnoses]}})
        if self.medications:
            conditions.append({"medications": {"$in": list(self.medications)}})
        if self.household_type:
            conditions.append({"household_type": {"$eq": str(self.household_type)}})
        if not conditions:
            return {}
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}

    def to_sql(self) -> tuple[sql.Composable, dict[str, Any]]:
        """A parameterised boolean expression over the ``chunks`` table, plus its params.

        Returns ``TRUE`` when there are no filters, so it can always follow ``WHERE``/``AND``.
        """
        clauses: list[sql.Composable] = []
        params: dict[str, Any] = {}

        def add(clause: LiteralString, name: str, value: Any) -> None:
            clauses.append(sql.SQL(clause).format(sql.Placeholder(name)))
            params[name] = value

        if self.learner_ids:
            add("learner_id = ANY({})", "f_learner_ids", list(self.learner_ids))
        if self.exclude_learner_ids:
            add("learner_id <> ALL({})", "f_exclude_learner_ids", list(self.exclude_learner_ids))
        if self.record_types:
            add("record_type = ANY({})", "f_record_types", [str(t) for t in self.record_types])
        if self.date_from:
            add("record_date >= {}", "f_date_from", self.date_from)
        if self.date_to:
            add("record_date <= {}", "f_date_to", self.date_to)
        if self.diagnoses:
            add("diagnoses && {}::text[]", "f_diagnoses", [str(d) for d in self.diagnoses])
        if self.medications:
            add("medications && {}::text[]", "f_medications", list(self.medications))
        if self.household_type:
            add("household_type = {}", "f_household_type", str(self.household_type))
        if not clauses:
            return sql.SQL("TRUE"), params
        return sql.SQL(" AND ").join(clauses), params
