"""SQL data access. Rows are written from ``model_dump()`` and read back via ``model_validate``."""

from collections.abc import Iterator
from pathlib import Path
from typing import LiteralString, cast

from psycopg import sql

from vergent.db.connection import get_conn
from vergent.models import ChunkRow, IndexableRecord, SeedData

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

TABLES = [
    "learners",
    "learner_medications",
    "home_environments",
    "records",
    "interventions",
    "progress_measures",
    "chunks",
]


def apply_schema(reset: bool = False) -> None:
    with get_conn() as conn:
        if reset:
            tables = sql.SQL(", ").join(sql.Identifier(t) for t in reversed(TABLES))
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(tables))
        # Trusted DDL shipped with the package, not user input.
        conn.execute(cast(LiteralString, SCHEMA_PATH.read_text()))


def insert_seed(data: SeedData) -> None:
    """Replace all learner data with ``data`` in a single transaction."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE learners RESTART IDENTITY CASCADE")
        cur.executemany(
            """INSERT INTO learners
               (learner_id, birth_year, diagnoses, support_level, communication_profile)
               VALUES (%(learner_id)s, %(birth_year)s, %(diagnoses)s, %(support_level)s,
                       %(communication_profile)s)""",
            [m.model_dump() for m in data.learners],
        )
        cur.executemany(
            """INSERT INTO learner_medications
               (learner_id, medication_name, dosage, start_date, end_date)
               VALUES (%(learner_id)s, %(medication_name)s, %(dosage)s, %(start_date)s,
                       %(end_date)s)""",
            [m.model_dump() for m in data.medications],
        )
        cur.executemany(
            """INSERT INTO home_environments
               (learner_id, household_type, home_languages, siblings, routine_stability,
                notes_redacted)
               VALUES (%(learner_id)s, %(household_type)s, %(home_languages)s, %(siblings)s,
                       %(routine_stability)s, %(notes)s)""",
            [m.model_dump() for m in data.home_environments],
        )
        cur.executemany(
            """INSERT INTO records
               (id, learner_id, record_type, record_date, title, body_redacted)
               VALUES (%(record_id)s, %(learner_id)s, %(record_type)s, %(record_date)s,
                       %(title)s, %(body)s)""",
            [m.model_dump() for m in data.records],
        )
        cur.executemany(
            """INSERT INTO interventions (id, learner_id, name, domain, start_date, end_date)
               VALUES (%(intervention_id)s, %(learner_id)s, %(name)s, %(domain)s,
                       %(start_date)s, %(end_date)s)""",
            [m.model_dump() for m in data.interventions],
        )
        cur.executemany(
            """INSERT INTO progress_measures
               (learner_id, intervention_id, domain, measure, score, measured_at)
               VALUES (%(learner_id)s, %(intervention_id)s, %(domain)s, %(measure)s,
                       %(score)s, %(measured_at)s)""",
            [m.model_dump() for m in data.progress_measures],
        )


def records_for_indexing() -> list[IndexableRecord]:
    """Records joined with learner metadata and the medications active on the record date."""
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT r.id AS record_id, r.learner_id, r.record_type, r.record_date, r.title,
                      r.body_redacted AS body, l.diagnoses, h.household_type,
                      ARRAY(SELECT DISTINCT m.medication_name
                              FROM learner_medications m
                             WHERE m.learner_id = r.learner_id
                               AND m.start_date <= r.record_date
                               AND (m.end_date IS NULL OR m.end_date >= r.record_date)
                             ORDER BY 1) AS medications
                 FROM records r
                 JOIN learners l USING (learner_id)
                 JOIN home_environments h USING (learner_id)
                ORDER BY r.id"""
        ).fetchall()
    return [IndexableRecord.model_validate(row) for row in rows]


def replace_chunks(chunks: list[ChunkRow]) -> None:
    """Replace the whole chunk table (chunks are derived data, rebuilt from records)."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks")
        cur.executemany(
            """INSERT INTO chunks
               (chunk_id, record_id, learner_id, chunk_index, text, record_type, record_date,
                diagnoses, medications, household_type)
               VALUES (%(chunk_id)s, %(record_id)s, %(learner_id)s, %(chunk_index)s, %(text)s,
                       %(record_type)s, %(record_date)s, %(diagnoses)s, %(medications)s,
                       %(household_type)s)""",
            [c.model_dump() for c in chunks],
        )


def fetch_chunks() -> list[ChunkRow]:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT chunk_id, record_id, learner_id, chunk_index, text, record_type,
                      record_date, diagnoses, medications, household_type
                 FROM chunks ORDER BY record_id, chunk_index"""
        ).fetchall()
    return [ChunkRow.model_validate(row) for row in rows]


def table_counts() -> dict[str, int]:
    with get_conn() as conn:
        counts: dict[str, int] = {}
        for t in TABLES:
            query = sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(t))
            row = conn.execute(query).fetchone()
            counts[t] = row["n"] if row else 0
        return counts


def iter_stored_text() -> Iterator[tuple[str, str]]:
    """Yield (location, text) for every free-text value stored, for PII leak checks."""
    queries: dict[str, LiteralString] = {
        "records.title": "SELECT id::text AS k, title AS t FROM records",
        "records.body_redacted": "SELECT id::text AS k, body_redacted AS t FROM records",
        "home_environments.notes_redacted": (
            "SELECT learner_id AS k, notes_redacted AS t FROM home_environments"
        ),
        "learners.communication_profile": (
            "SELECT learner_id AS k, communication_profile AS t FROM learners"
        ),
        "chunks.text": "SELECT chunk_id AS k, text AS t FROM chunks",
    }
    with get_conn() as conn:
        for location, query in queries.items():
            for row in conn.execute(query):
                yield f"{location}[{row['k']}]", row["t"]
