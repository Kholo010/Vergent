"""Shared Hybrid RAG entry point for the forms and conversational tools."""

from collections.abc import Callable
from datetime import date

from vergent.models import SearchResult
from vergent.retrieval.filters import SearchFilters
from vergent.retrieval.hybrid import hybrid_search

CANDIDATES_PER_SOURCE = 60


def retrieve(
    query: str,
    learner_id: str,
    *,
    date_to: date,
    date_from: date | None = None,
    peers: bool = False,
    search: Callable[..., SearchResult] = hybrid_search,
) -> SearchResult:
    """Only matching can look beyond the target. Never allow an unscoped query."""
    filters = SearchFilters(
        learner_ids=[] if peers else [learner_id],
        exclude_learner_ids=[learner_id] if peers else [],
        date_from=date_from,
        date_to=date_to,
    )
    if peers:
        # Keep both candidate lists for learner aggregation and per-match evidence.
        return search(query, filters, top_k=CANDIDATES_PER_SOURCE, top_n=2 * CANDIDATES_PER_SOURCE)
    return search(query, filters)
