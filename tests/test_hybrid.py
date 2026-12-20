from datetime import date
from typing import Any

import pytest

from vergent.config import MissingSettingError, Settings
from vergent.models import ChunkRow
from vergent.retrieval import hybrid
from vergent.retrieval.filters import SearchFilters
from vergent.retrieval.semantic import semantic_search

SETTINGS = Settings(_env_file=None, rrf_k=60, learner_top_chunks=2)


def chunk(i: int, learner: str) -> ChunkRow:
    return ChunkRow(
        chunk_id=f"rec{i}-c0",
        record_id=i,
        learner_id=learner,
        chunk_index=0,
        text=f"note {i}",
        record_type="session_note",
        record_date=date(2026, 3, 1),
        diagnoses=["ADHD"],
        medications=[],
        household_type="two_parent",
    )


STORE = {c.chunk_id: c for c in [chunk(1, "L-001"), chunk(2, "L-001"), chunk(3, "L-002")]}


@pytest.fixture(autouse=True)
def fake_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        hybrid.repo, "fetch_chunks_by_ids", lambda ids: {i: STORE[i] for i in ids if i in STORE}
    )


def source(ids: list[str], seen: list | None = None):
    def search(query: str, filters: SearchFilters, top_k: int) -> list[str]:
        if seen is not None:
            seen.append((query, filters, top_k))
        return ids[:top_k]

    return search


def test_fuses_sources_and_groups_by_learner() -> None:
    seen: list = []
    filters = SearchFilters(diagnoses=["ADHD"])
    result = hybrid.hybrid_search(
        "focus",
        filters,
        top_k=5,
        top_n=2,
        settings=SETTINGS,
        sources={
            "semantic": source(["rec1-c0", "rec3-c0"], seen),
            "keyword": source(["rec3-c0", "rec2-c0"], seen),
        },
    )
    # both sources received the same query, filters and top_k
    assert seen == [("focus", filters, 5), ("focus", filters, 5)]
    assert result.sources == {"semantic": 2, "keyword": 2}
    assert [c.chunk.chunk_id for c in result.chunks] == ["rec3-c0", "rec1-c0"]  # cut to top_n
    assert (result.chunks[0].semantic_rank, result.chunks[0].keyword_rank) == (2, 1)
    assert (result.chunks[1].semantic_rank, result.chunks[1].keyword_rank) == (1, None)
    # learners are aggregated over all fused chunks, not only the top_n
    assert {m.learner_id: m.hits for m in result.learners} == {"L-001": 2, "L-002": 1}
    assert result.warnings == []


def test_degrades_when_a_source_has_an_api_error() -> None:
    def broken(*_: Any) -> list[str]:
        raise MissingSettingError("OPENAI_API_KEY is not set.")

    result = hybrid.hybrid_search(
        "focus",
        settings=SETTINGS,
        sources={"semantic": broken, "keyword": source(["rec1-c0"])},
    )
    assert [c.chunk.chunk_id for c in result.chunks] == ["rec1-c0"]
    assert result.sources == {"keyword": 1}
    assert result.warnings == ["semantic search unavailable: OPENAI_API_KEY is not set."]


def test_all_sources_failing_raises() -> None:
    def broken(*_: Any) -> list[str]:
        raise MissingSettingError("no key")

    with pytest.raises(hybrid.RetrievalError, match="no key"):
        hybrid.hybrid_search("q", settings=SETTINGS, sources={"semantic": broken})


def test_unexpected_errors_propagate() -> None:
    def buggy(*_: Any) -> list[str]:
        raise KeyError("bug")

    with pytest.raises(KeyError):
        hybrid.hybrid_search(
            "q", settings=SETTINGS, sources={"semantic": buggy, "keyword": source([])}
        )


def test_stale_index_ids_are_dropped_with_warning() -> None:
    result = hybrid.hybrid_search(
        "q", settings=SETTINGS, sources={"semantic": source(["rec99-c0", "rec1-c0"])}
    )
    assert [c.chunk.chunk_id for c in result.chunks] == ["rec1-c0"]
    assert "not found in Postgres" in result.warnings[0]


class FakeEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [0.5, 0.5]


class FakeIndex:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def query(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs

        class Match:
            def __init__(self, i: str) -> None:
                self.id = i

        class Response:
            matches = [Match("rec2-c0"), Match("rec1-c0")]

        return Response()


def test_semantic_search_passes_filter_and_keeps_order() -> None:
    index = FakeIndex()
    ids = semantic_search(
        "q", SearchFilters(learner_ids=["L-001"]), 7, embedder=FakeEmbedder(), index=index
    )
    assert ids == ["rec2-c0", "rec1-c0"]
    assert index.kwargs == {
        "vector": [0.5, 0.5],
        "top_k": 7,
        "include_metadata": False,
        "filter": {"learner_id": {"$in": ["L-001"]}},
    }


def test_semantic_search_omits_empty_filter_and_skips_blank_query() -> None:
    index = FakeIndex()
    semantic_search("q", SearchFilters(), 3, embedder=FakeEmbedder(), index=index)
    assert "filter" not in index.kwargs
    assert semantic_search("  ", SearchFilters(), 3, embedder=FakeEmbedder(), index=index) == []


def test_stale_vector_metadata_cannot_bypass_scope() -> None:
    result = hybrid.hybrid_search(
        "focus",
        SearchFilters(learner_ids=["L-001"]),
        sources={"semantic": source(["rec3-c0", "rec1-c0"]), "keyword": source(["rec1-c0"])},
    )
    assert [hit.chunk.chunk_id for hit in result.chunks] == ["rec1-c0"]
    assert [match.learner_id for match in result.learners] == ["L-001"]
    assert result.warnings
