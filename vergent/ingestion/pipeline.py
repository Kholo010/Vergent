"""Ingestion: records -> chunks (Postgres) -> embeddings -> vectors (Pinecone).

Postgres is the source of truth. Pinecone is derived from the ``chunks`` table and holds only
vectors plus the whitelisted ``PineconeMetadata``: never chunk text.
"""

import logging
from collections.abc import Callable, Sequence
from itertools import batched
from typing import Any, Protocol

from llama_index.core.node_parser import SentenceSplitter

from vergent.config import Settings, get_settings
from vergent.db import repositories as repo
from vergent.models import ChunkRow, IndexableRecord, PineconeMetadata

log = logging.getLogger(__name__)

BATCH_SIZE = 100


class Embedder(Protocol):
    def get_text_embedding_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]: ...


class VectorIndex(Protocol):
    def upsert(self, *, vectors: Sequence[dict[str, Any]], **kwargs: Any) -> Any: ...
    def delete(self, *, delete_all: bool = False, **kwargs: Any) -> Any: ...


# --- Chunking --------------------------------------------------------------------------------


def build_chunks(
    records: Sequence[IndexableRecord], settings: Settings | None = None
) -> list[ChunkRow]:
    settings = settings or get_settings()
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks: list[ChunkRow] = []
    for record in records:
        text = f"{record.title}\n{record.body}"
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append(
                ChunkRow(
                    chunk_id=f"rec{record.record_id}-c{i}",
                    record_id=record.record_id,
                    learner_id=record.learner_id,
                    chunk_index=i,
                    text=piece,
                    record_type=record.record_type,
                    record_date=record.record_date,
                    diagnoses=record.diagnoses,
                    medications=record.medications,
                    household_type=record.household_type,
                )
            )
    return chunks


def to_pinecone_payload(chunk: ChunkRow, vector: list[float]) -> dict[str, Any]:
    # Only whitelisted fields are copied; PineconeMetadata(extra="forbid") rejects anything else.
    metadata = PineconeMetadata.model_validate(
        chunk.model_dump(include=set(PineconeMetadata.model_fields))
    )
    return {"id": chunk.chunk_id, "values": vector, "metadata": metadata.to_pinecone()}


# --- Errors --------------------------------------------------------------------------------

BILLING_URL = "https://platform.openai.com/settings/organization/billing/"


def describe_indexing_error(exc: BaseException) -> str | None:
    """One-line, actionable message for a known OpenAI/Pinecone failure; None if unknown."""
    import openai
    from pinecone import PineconeError, UnauthorizedError

    if isinstance(exc, openai.RateLimitError):
        if exc.code == "insufficient_quota":
            return f"OpenAI account has no credits remaining. Add credits at {BILLING_URL}"
        return "OpenAI rate limit reached. Wait a minute and rerun."
    if isinstance(exc, openai.AuthenticationError):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY in .env."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach OpenAI. Check your network connection."
    if isinstance(exc, openai.APIError):
        return f"OpenAI API error: {exc.message}"
    if isinstance(exc, UnauthorizedError):
        return "Pinecone rejected the API key. Check PINECONE_API_KEY in .env."
    if isinstance(exc, PineconeError):
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        return f"Pinecone error: {first_line}"
    return None


# --- Stages ----------------------------------------------------------------------------------


def index_postgres(settings: Settings | None = None) -> int:
    """Chunk every record and replace the ``chunks`` table. Needs no API keys."""
    chunks = build_chunks(repo.records_for_indexing(), settings)
    repo.replace_chunks(chunks)
    log.info("wrote %d chunks to Postgres", len(chunks))
    return len(chunks)


def embed_and_upsert(
    chunks: Sequence[ChunkRow],
    embedder: Embedder,
    index: VectorIndex,
    rebuild: bool = False,
    on_batch: Callable[[int], None] | None = None,
) -> int:
    """Embed chunk text and upsert vectors in batches. Dependencies are injected for testing."""
    if rebuild:
        index.delete(delete_all=True)
    done = 0
    for batch in batched(chunks, BATCH_SIZE):
        vectors = embedder.get_text_embedding_batch([c.text for c in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(f"expected {len(batch)} embeddings, got {len(vectors)}")
        index.upsert(
            vectors=[to_pinecone_payload(c, v) for c, v in zip(batch, vectors, strict=True)],
            show_progress=False,
        )
        done += len(batch)
        if on_batch:
            on_batch(done)
    return done


def ensure_index(pc: Any, settings: Settings) -> None:
    """Create the serverless index if it does not exist."""
    from pinecone import ServerlessSpec

    if not pc.has_index(settings.pinecone_index):
        log.info("creating Pinecone index %s", settings.pinecone_index)
        pc.create_index(
            name=settings.pinecone_index,
            dimension=settings.embed_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )


def index_pinecone(rebuild: bool = False, settings: Settings | None = None) -> int:
    """Embed all chunks from Postgres with OpenAI and upsert them into Pinecone."""
    from llama_index.embeddings.openai import OpenAIEmbedding
    from pinecone import Pinecone

    settings = settings or get_settings()
    embedder = OpenAIEmbedding(
        model=settings.embed_model,
        api_key=settings.require("openai_api_key"),
        embed_batch_size=BATCH_SIZE,
        max_retries=settings.embed_max_retries,
    )
    pc = Pinecone(api_key=settings.require("pinecone_api_key"))
    ensure_index(pc, settings)
    chunks = repo.fetch_chunks()
    index: Any = pc.Index(settings.pinecone_index)  # REST Index; satisfies VectorIndex
    return embed_and_upsert(
        chunks,
        embedder,
        index,
        rebuild=rebuild,
        on_batch=lambda n: log.info("upserted %d/%d vectors", n, len(chunks)),
    )
