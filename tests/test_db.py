"""Integration tests for seeding and indexing against PostgreSQL (skipped if unreachable)."""

import pytest

from vergent.db import connection
from vergent.db import repositories as repo
from vergent.ingestion.redact import Redactor
from vergent.models import RawSeed

pytestmark = pytest.mark.db


def test_seed_and_index_roundtrip(seeded: RawSeed) -> None:
    counts = repo.table_counts()
    assert counts["learners"] == 8
    assert counts["records"] == len(seeded.records)
    assert counts["progress_measures"] == len(seeded.progress_measures)
    assert counts["chunks"] >= counts["records"]
    assert len({c.record_id for c in repo.fetch_chunks()}) == counts["records"]

    # Stored text is PII-free.
    checker = Redactor(seeded.identity_map, seeded.guardian_names)
    assert [leak for _, t in repo.iter_stored_text() for leak in checker.find_leaks(t)] == []

    # Full-text search finds chunks by an exact term; filter fields are populated.
    with connection.get_conn() as conn:
        rows = conn.execute(
            """SELECT chunk_id, learner_id, record_type FROM chunks
                WHERE tsv @@ websearch_to_tsquery('english', 'quarterly assessment')"""
        ).fetchall()
    assert rows and all(r["record_type"] == "assessment" for r in rows)


def test_active_medications_follow_record_date(seeded: RawSeed) -> None:
    for rec in repo.records_for_indexing():
        expected = sorted(
            {
                m.medication_name
                for m in seeded.medications
                if m.learner_id == rec.learner_id and m.active_on(rec.record_date)
            }
        )
        assert rec.medications == expected
