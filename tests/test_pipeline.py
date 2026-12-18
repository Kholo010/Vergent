from datetime import date
from typing import Any

import pytest

from vergent.config import Settings
from vergent.ingestion import pipeline
from vergent.models import ChunkRow, IndexableRecord, PineconeMetadata

SETTINGS = Settings(_env_file=None, chunk_size=64, chunk_overlap=8)


def make_record(record_id: int = 1, body: str = "L-001 was calm and engaged.") -> IndexableRecord:
    return IndexableRecord(
        record_id=record_id,
        learner_id="L-001",
        record_type="session_note",
        record_date=date(2026, 3, 14),
        title="Session note: social",
        body=body,
        diagnoses=["ASD", "ADHD"],
        medications=["methylphenidate"],
        household_type="single_parent",
    )


def test_build_chunks_ids_and_metadata() -> None:
    long_body = " ".join(f"Sentence number {i} about regulation goals." for i in range(40))
    chunks = pipeline.build_chunks([make_record(1), make_record(2, long_body)], SETTINGS)
    assert chunks[0].chunk_id == "rec1-c0"
    assert chunks[0].text.startswith("Session note: social\n")
    long_chunks = [c for c in chunks if c.record_id == 2]
    assert len(long_chunks) > 1
    assert [c.chunk_id for c in long_chunks] == [f"rec2-c{i}" for i in range(len(long_chunks))]
    assert all(c.medications == ["methylphenidate"] and c.learner_id == "L-001" for c in chunks)
    # stable across runs
    assert chunks == pipeline.build_chunks([make_record(1), make_record(2, long_body)], SETTINGS)


def test_pinecone_payload_whitelist() -> None:
    chunk = pipeline.build_chunks([make_record()], SETTINGS)[0]
    payload = pipeline.to_pinecone_payload(chunk, [0.1, 0.2])
    assert payload["id"] == "rec1-c0"
    assert payload["values"] == [0.1, 0.2]
    meta = payload["metadata"]
    assert set(meta) <= set(PineconeMetadata.model_fields)
    assert "text" not in meta and chunk.text not in str(meta)
    assert meta["record_date"] == 20260314


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def get_text_embedding_batch(self, texts: list[str], **_: Any) -> list[list[float]]:
        self.calls.append(len(texts))
        return [[float(len(t))] for t in texts]


class FakeIndex:
    def __init__(self) -> None:
        self.upserts: list[list[dict[str, Any]]] = []
        self.deleted = False

    def upsert(self, *, vectors: Any, **_: Any) -> None:
        self.upserts.append(list(vectors))

    def delete(self, *, delete_all: bool = False, **_: Any) -> None:
        self.deleted = delete_all


@pytest.fixture
def chunks() -> list[ChunkRow]:
    records = [make_record(i) for i in range(1, 251)]
    return pipeline.build_chunks(records, SETTINGS)


def test_embed_and_upsert_batches(chunks: list[ChunkRow]) -> None:
    embedder, index = FakeEmbedder(), FakeIndex()
    progress: list[int] = []
    n = pipeline.embed_and_upsert(chunks, embedder, index, on_batch=progress.append)
    assert n == 250
    assert embedder.calls == [100, 100, 50]
    assert [len(batch) for batch in index.upserts] == [100, 100, 50]
    assert progress == [100, 200, 250]
    assert not index.deleted


def test_embed_and_upsert_rebuild_deletes_first(chunks: list[ChunkRow]) -> None:
    index = FakeIndex()
    pipeline.embed_and_upsert(chunks[:5], FakeEmbedder(), index, rebuild=True)
    assert index.deleted


def test_embedding_count_mismatch_raises(chunks: list[ChunkRow]) -> None:
    class ShortEmbedder(FakeEmbedder):
        def get_text_embedding_batch(self, texts: list[str], **_: Any) -> list[list[float]]:
            return [[0.0]]

    with pytest.raises(RuntimeError, match="expected"):
        pipeline.embed_and_upsert(chunks[:3], ShortEmbedder(), FakeIndex())


def test_index_pinecone_requires_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from vergent.config import MissingSettingError

    with pytest.raises(MissingSettingError, match="OPENAI_API_KEY"):
        pipeline.index_pinecone(settings=SETTINGS)


def _openai_error(cls: type, status: int, code: str | None = None) -> Exception:
    import httpx

    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    response = httpx.Response(status, request=request)
    return cls("error", response=response, body={"code": code, "message": "error"})


def test_describe_indexing_error() -> None:
    import openai
    from pinecone import PineconeError

    quota = _openai_error(openai.RateLimitError, 429, "insufficient_quota")
    assert "no credits" in (pipeline.describe_indexing_error(quota) or "")
    rate = _openai_error(openai.RateLimitError, 429, "rate_limit_exceeded")
    assert "rate limit" in (pipeline.describe_indexing_error(rate) or "")
    auth = _openai_error(openai.AuthenticationError, 401)
    assert "OPENAI_API_KEY" in (pipeline.describe_indexing_error(auth) or "")
    assert pipeline.describe_indexing_error(PineconeError("index busy\ndetails")) == (
        "Pinecone error: index busy"
    )
    assert pipeline.describe_indexing_error(ValueError("bug")) is None


def test_embedder_uses_configured_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class StopHere(Exception):
        pass

    def fake_embedding(**kwargs: Any) -> None:
        captured.update(kwargs)
        raise StopHere

    monkeypatch.setattr("llama_index.embeddings.openai.OpenAIEmbedding", fake_embedding)
    settings = Settings(_env_file=None, openai_api_key="sk-test", embed_max_retries=1)
    with pytest.raises(StopHere):
        pipeline.index_pinecone(settings=settings)
    assert captured["max_retries"] == 1
