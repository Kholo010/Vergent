from datetime import date

import pytest
from pydantic import ValidationError

from vergent.retrieval.filters import SearchFilters


def test_empty_filters() -> None:
    filters = SearchFilters()
    assert filters.to_pinecone() == {}
    where, params = filters.to_sql()
    assert where.as_string(None) == "TRUE"
    assert params == {}


def test_single_filter_is_not_wrapped_in_and() -> None:
    assert SearchFilters(learner_ids=["L-001"]).to_pinecone() == {"learner_id": {"$in": ["L-001"]}}


def test_all_filters() -> None:
    filters = SearchFilters(
        learner_ids=["L-001", "L-002"],
        exclude_learner_ids=["L-003"],
        record_types=["session_note"],
        date_from=date(2026, 2, 1),
        date_to=date(2026, 3, 31),
        diagnoses=["ADHD"],
        medications=["methylphenidate"],
        household_type="single_parent",
    )
    assert filters.to_pinecone() == {
        "$and": [
            {"learner_id": {"$in": ["L-001", "L-002"]}},
            {"learner_id": {"$nin": ["L-003"]}},
            {"record_type": {"$in": ["session_note"]}},
            {"record_date": {"$gte": 20260201}},
            {"record_date": {"$lte": 20260331}},
            {"diagnoses": {"$in": ["ADHD"]}},
            {"medications": {"$in": ["methylphenidate"]}},
            {"household_type": {"$eq": "single_parent"}},
        ]
    }
    where, params = filters.to_sql()
    assert where.as_string(None) == (
        "learner_id = ANY(%(f_learner_ids)s) AND learner_id <> ALL(%(f_exclude_learner_ids)s)"
        " AND record_type = ANY(%(f_record_types)s) AND record_date >= %(f_date_from)s"
        " AND record_date <= %(f_date_to)s AND diagnoses && %(f_diagnoses)s::text[]"
        " AND medications && %(f_medications)s::text[]"
        " AND household_type = %(f_household_type)s"
    )
    assert params == {
        "f_learner_ids": ["L-001", "L-002"],
        "f_exclude_learner_ids": ["L-003"],
        "f_record_types": ["session_note"],
        "f_date_from": date(2026, 2, 1),
        "f_date_to": date(2026, 3, 31),
        "f_diagnoses": ["ADHD"],
        "f_medications": ["methylphenidate"],
        "f_household_type": "single_parent",
    }


def test_values_are_parameters_not_sql() -> None:
    where, params = SearchFilters(medications=["x'); DROP TABLE chunks; --"]).to_sql()
    assert "DROP" not in where.as_string(None)
    assert params["f_medications"] == ["x'); DROP TABLE chunks; --"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"date_from": date(2026, 5, 1), "date_to": date(2026, 4, 1)},
        {"learner_ids": ["L-001"], "exclude_learner_ids": ["L-001"]},
        {"diagnoses": ["flu"]},
        {"learner_ids": ["Thandi"]},
        {"record_types": ["email"]},
        {"unknown": 1},
    ],
)
def test_invalid_filters(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        SearchFilters(**kwargs)
