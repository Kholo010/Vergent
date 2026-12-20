"""Hybrid retrieval: semantic + keyword search in parallel, fused with RRF, grouped by learner."""

import logging
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor

from vergent.config import Settings, get_settings
from vergent.db import repositories as repo
from vergent.errors import describe_api_error, is_external_api_error
from vergent.models import RetrievedChunk, SearchResult
from vergent.retrieval.filters import SearchFilters
from vergent.retrieval.fusion import aggregate_by_learner, reciprocal_rank_fusion
from vergent.retrieval.keyword import keyword_search
from vergent.retrieval.semantic import semantic_search

log = logging.getLogger(__name__)

SearchFn = Callable[[str, SearchFilters, int], list[str]]

DEFAULT_SOURCES: dict[str, SearchFn] = {"semantic": semantic_search, "keyword": keyword_search}


class RetrievalError(RuntimeError):
    """Raised when no search source could return results."""


def hybrid_search(
    query: str,
    filters: SearchFilters | None = None,
    *,
    top_k: int | None = None,
    top_n: int | None = None,
    sources: Mapping[str, SearchFn] | None = None,
    settings: Settings | None = None,
) -> SearchResult:
    """Run every source with the same filters, fuse with RRF and aggregate by learner.

    - ``top_k``: candidates per source; ``top_n``: fused chunks returned.
    - Learners are ranked over *all* fused candidates, not just the top_n chunks.
    - If a source fails with an external-API error (e.g. no OpenAI key or credits), the search
      continues with the remaining sources and the result carries a warning. Any other
      exception propagates.
    """
    settings = settings or get_settings()
    filters = filters or SearchFilters()
    top_k = top_k or settings.retrieval_top_k
    top_n = top_n or settings.retrieval_top_n
    sources = sources or DEFAULT_SOURCES

    rankings: dict[str, list[str]] = {}
    warnings: list[str] = []
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        futures = {name: pool.submit(fn, query, filters, top_k) for name, fn in sources.items()}
        for name, future in futures.items():
            try:
                rankings[name] = future.result()
            except Exception as exc:
                if not is_external_api_error(exc):
                    raise
                message = f"{name} search unavailable: {describe_api_error(exc) or exc}"
                log.warning(message)
                warnings.append(message)
    if not rankings:
        raise RetrievalError("; ".join(warnings))

    fused = reciprocal_rank_fusion(rankings, k=settings.rrf_k)
    chunks = repo.fetch_chunks_by_ids([h.chunk_id for h in fused])
    if missing := [h.chunk_id for h in fused if h.chunk_id not in chunks]:
        warnings.append(
            f"{len(missing)} indexed chunk(s) not found in Postgres (index out of date); "
            "run scripts/build_index.py --rebuild"
        )
        fused = [h for h in fused if h.chunk_id in chunks]

    eligible = [h for h in fused if filters.matches(chunks[h.chunk_id])]
    if len(eligible) != len(fused):
        warnings.append("Excluded indexed records that no longer match the requested filters.")
        fused = eligible

    learners = aggregate_by_learner(
        fused, {cid: c.learner_id for cid, c in chunks.items()}, settings.learner_top_chunks
    )
    top = [
        RetrievedChunk(
            chunk=chunks[h.chunk_id],
            score=h.score,
            semantic_rank=h.ranks.get("semantic"),
            keyword_rank=h.ranks.get("keyword"),
        )
        for h in fused[:top_n]
    ]
    return SearchResult(
        query=query,
        chunks=top,
        learners=learners,
        sources={name: len(ids) for name, ids in rankings.items()},
        warnings=warnings,
    )
