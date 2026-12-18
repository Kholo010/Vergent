"""Integration test against a real PostgreSQL. Uses a separate `vergent_test` database and is
skipped when PostgreSQL is unreachable."""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from vergent import config
from vergent.data.generator import generate
from vergent.db import connection
from vergent.db import repositories as repo
from vergent.ingestion.pipeline import index_postgres
from vergent.ingestion.redact import Redactor, redact_seed

pytestmark = pytest.mark.db
TEST_DB = "vergent_test"


@pytest.fixture(scope="module")
def test_db(monkeypatch_module: pytest.MonkeyPatch) -> Iterator[None]:
    base = config.Settings().database_url
    try:
        with psycopg.connect(base, connect_timeout=2, autocommit=True) as admin:
            exists = admin.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)
            ).fetchone()
            if not exists:
                admin.execute(f"CREATE DATABASE {TEST_DB}")
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not reachable")

    monkeypatch_module.setenv("DATABASE_URL", make_conninfo(base, dbname=TEST_DB))
    config.get_settings.cache_clear()
    connection.close_pool()
    yield
    connection.close_pool()
    config.get_settings.cache_clear()


@pytest.fixture(scope="module")
def monkeypatch_module() -> Iterator[pytest.MonkeyPatch]:
    with pytest.MonkeyPatch.context() as mp:
        yield mp


def test_seed_and_index_roundtrip(test_db: None) -> None:
    raw = generate(n_learners=3, seed=1)
    data, _ = redact_seed(raw)
    repo.apply_schema(reset=True)
    repo.insert_seed(data)

    counts = repo.table_counts()
    assert counts["learners"] == 3
    assert counts["records"] == len(data.records)
    assert counts["progress_measures"] == len(data.progress_measures)

    n = index_postgres()
    assert n >= len(data.records) == len({c.record_id for c in repo.fetch_chunks()})

    # Stored text is PII-free.
    checker = Redactor(raw.identity_map, raw.guardian_names)
    assert [leak for _, t in repo.iter_stored_text() for leak in checker.find_leaks(t)] == []

    # Full-text search finds chunks by an exact term; filters fields are populated.
    with connection.get_conn() as conn:
        rows = conn.execute(
            """SELECT chunk_id, learner_id, record_type FROM chunks
                WHERE tsv @@ websearch_to_tsquery('english', 'quarterly assessment')"""
        ).fetchall()
    assert rows and all(r["record_type"] == "assessment" for r in rows)


def test_active_medications_follow_record_date(test_db: None) -> None:
    raw = generate(n_learners=3, seed=1)  # same data as the roundtrip test loaded
    for rec in repo.records_for_indexing():
        expected = sorted(
            {
                m.medication_name
                for m in raw.medications
                if m.learner_id == rec.learner_id and m.active_on(rec.record_date)
            }
        )
        assert rec.medications == expected
