"""Keyword search and filter parity against a real PostgreSQL (skipped if unreachable)."""

from datetime import date
from typing import Any

import pytest

from vergent.db import repositories as repo
from vergent.ingestion.pipeline import to_pinecone_payload
from vergent.models import RawSeed
from vergent.retrieval.filters import SearchFilters
from vergent.retrieval.keyword import keyword_search

pytestmark = pytest.mark.db


def pinecone_matches(meta: dict[str, Any], flt: dict[str, Any]) -> bool:
    """Minimal evaluator of the Pinecone filter operators that SearchFilters emits."""
    if not flt:
        return True
    if "$and" in flt:
        return all(pinecone_matches(meta, sub) for sub in flt["$and"])
    ((field, cond),) = flt.items()
    ((op, expected),) = cond.items()
    value = meta.get(field)
    if op == "$nin":
        return value is None or value not in expected
    if value is None:
        return False
    if op == "$in":
        return any(v in expected for v in value) if isinstance(value, list) else value in expected
    if op == "$eq":
        return value == expected
    if op == "$gte":
        return value >= expected
    if op == "$lte":
        return value <= expected
    raise AssertionError(f"unexpected operator {op}")


def filter_cases(seeded: RawSeed) -> list[SearchFilters]:
    meds = sorted({m.medication_name for m in seeded.medications})
    learners = [learner.learner_id for learner in seeded.learners]
    return [
        SearchFilters(),
        SearchFilters(learner_ids=learners[:2]),
        SearchFilters(exclude_learner_ids=[learners[0]]),
        SearchFilters(record_types=["assessment", "report"]),
        SearchFilters(date_from=date(2026, 3, 1), date_to=date(2026, 5, 31)),
        SearchFilters(date_to=date(2026, 1, 31)),
        SearchFilters(diagnoses=["ADHD", "dyslexia"]),
        SearchFilters(medications=meds[:1]),
        SearchFilters(medications=meds),
        SearchFilters(household_type="kinship_care"),
        SearchFilters(
            exclude_learner_ids=[learners[1]],
            record_types=["session_note"],
            diagnoses=["ASD"],
            date_from=date(2026, 6, 1),
        ),
    ]


def test_sql_and_pinecone_filters_select_the_same_chunks(seeded: RawSeed) -> None:
    assert seeded.medications, "fixture should include medicated learners"
    payloads = [
        (c.chunk_id, to_pinecone_payload(c, [0.0])["metadata"]) for c in repo.fetch_chunks()
    ]
    for filters in filter_cases(seeded):
        via_pinecone = {
            cid for cid, meta in payloads if pinecone_matches(meta, filters.to_pinecone())
        }
        via_sql = repo.filter_chunk_ids(*filters.to_sql())
        assert via_sql == via_pinecone, filters
        assert via_sql or filters.household_type, f"case selects nothing: {filters}"


def test_keyword_search_ranks_exact_terms(seeded: RawSeed) -> None:
    ids = keyword_search("quarterly assessment", SearchFilters(), top_k=10)
    chunks = repo.fetch_chunks_by_ids(ids)
    assert len(ids) == 10
    assert all(chunks[i].record_type == "assessment" for i in ids[:5])


def test_keyword_search_respects_filters(seeded: RawSeed) -> None:
    learner = seeded.learners[0].learner_id
    filters = SearchFilters(learner_ids=[learner], record_types=["session_note"])
    ids = keyword_search("session regulation calm", filters, top_k=50)
    assert ids
    chunks = repo.fetch_chunks_by_ids(ids)
    assert {(c.learner_id, c.record_type) for c in chunks.values()} == {(learner, "session_note")}


def test_keyword_search_handles_long_and_empty_queries(seeded: RawSeed) -> None:
    profile = (
        "Learner with ASD and sensory processing difficulties, minimally verbal, uses an AAC "
        "device, lives in an extended family household with low routine stability"
    )
    assert keyword_search(profile, SearchFilters(), top_k=5)  # OR semantics: long text matches
    assert keyword_search("the and of", SearchFilters(), top_k=5) == []  # stopwords only
    assert keyword_search("   ", SearchFilters(), top_k=5) == []


def test_bm25_prefers_rare_discriminative_terms(seeded: RawSeed) -> None:
    """An exact assessment title should outrank notes containing only the common term."""
    hits = keyword_search("session quarterly assessment", SearchFilters(), top_k=5)
    rows = repo.fetch_chunks_by_ids(hits)
    assert len(hits) == 5
    assert all("quarterly assessment" in rows[key].text.lower() for key in hits)
