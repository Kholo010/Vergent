"""Shared fixtures. DB fixtures use a separate `vergent_test` database and skip if PostgreSQL
is unreachable, so `pytest` never touches the seeded development data."""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from vergent import config
from vergent.data.generator import generate
from vergent.db import connection
from vergent.db import repositories as repo
from vergent.ingestion.pipeline import index_postgres
from vergent.ingestion.redact import redact_seed
from vergent.models import RawSeed

TEST_DB = "vergent_test"


@pytest.fixture(scope="session")
def test_database() -> Iterator[None]:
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

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATABASE_URL", make_conninfo(base, dbname=TEST_DB))
        config.get_settings.cache_clear()
        connection.close_pool()
        yield
        connection.close_pool()
    config.get_settings.cache_clear()


def load(n_learners: int, seed: int) -> RawSeed:
    """Reset the test DB and load a redacted, chunked dataset. Returns the raw seed."""
    raw = generate(n_learners=n_learners, seed=seed)
    data, _ = redact_seed(raw)
    repo.apply_schema(reset=True)
    repo.insert_seed(data)
    index_postgres()
    return raw


@pytest.fixture(scope="module")
def seeded(test_database: None) -> RawSeed:
    """A small dataset (8 learners) loaded once per test module."""
    return load(n_learners=8, seed=3)
