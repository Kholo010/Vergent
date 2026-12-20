"""Keyword search: PostgreSQL full-text search over chunks."""

from vergent.db import repositories as repo
from vergent.retrieval.filters import SearchFilters


def keyword_search(query: str, filters: SearchFilters, top_k: int) -> list[str]:
    """Chunk ids ranked by ``ts_rank_cd``, restricted by ``filters``."""
    where, params = filters.to_sql()
    return repo.keyword_search(query, where, params, limit=top_k)
