"""Semantic search: OpenAI query embedding + Pinecone vector query."""

from functools import lru_cache
from typing import Any, Protocol

from vergent.config import get_settings
from vergent.retrieval.filters import SearchFilters


class QueryEmbedder(Protocol):
    def get_query_embedding(self, query: str) -> list[float]: ...


@lru_cache(maxsize=1)
def _default_clients() -> tuple[QueryEmbedder, Any]:
    """Embedding model and Pinecone index, built once per process from settings."""
    from llama_index.embeddings.openai import OpenAIEmbedding
    from pinecone import Pinecone

    settings = get_settings()
    embedder = OpenAIEmbedding(
        model=settings.embed_model,
        api_key=settings.require("openai_api_key"),
        max_retries=settings.embed_max_retries,
    )
    index = Pinecone(api_key=settings.require("pinecone_api_key")).Index(settings.pinecone_index)
    return embedder, index


def semantic_search(
    query: str,
    filters: SearchFilters,
    top_k: int,
    *,
    embedder: QueryEmbedder | None = None,
    index: Any = None,
) -> list[str]:
    """Chunk ids ranked by cosine similarity, restricted by ``filters`` (applied in Pinecone)."""
    if not query.strip():
        return []
    if embedder is None or index is None:
        default_embedder, default_index = _default_clients()
        embedder, index = embedder or default_embedder, index or default_index
    kwargs: dict[str, Any] = {
        "vector": embedder.get_query_embedding(query),
        "top_k": top_k,
        "include_metadata": False,
    }
    if pinecone_filter := filters.to_pinecone():
        kwargs["filter"] = pinecone_filter
    return [match.id for match in index.query(**kwargs).matches]
