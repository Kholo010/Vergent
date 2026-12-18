"""PostgreSQL connection pool."""

from collections.abc import Generator
from contextlib import contextmanager

from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from vergent.config import get_settings

_pool: ConnectionPool[Connection[DictRow]] | None = None


def get_pool() -> ConnectionPool[Connection[DictRow]]:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            get_settings().database_url,
            min_size=1,
            max_size=5,
            kwargs={"row_factory": dict_row},
            connection_class=Connection[DictRow],
            open=True,
        )
    return _pool


@contextmanager
def get_conn() -> Generator[Connection[DictRow]]:
    """Yield a pooled connection; commits on success, rolls back on error."""
    with get_pool().connection() as conn:
        yield conn


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
