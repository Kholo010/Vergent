"""Application settings, loaded from environment variables and `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MissingSettingError(RuntimeError):
    """Raised when a setting needed for the current operation is not configured."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://vergent:vergent@localhost:5432/vergent"

    openai_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    pinecone_index: str = "vergent"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    # Applied by both the OpenAI client and LlamaIndex's retry loop, so attempts multiply.
    embed_max_retries: int = 2
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Hybrid retrieval (docs/architecture.md §4-5)
    retrieval_top_k: int = 20  # candidates per source (semantic, keyword)
    retrieval_top_n: int = 12  # fused chunks returned
    rrf_k: int = 60
    learner_top_chunks: int = 3  # learner_score = sum of a learner's top-N chunk scores

    # Generation (docs/architecture.md §5.2-6)
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_max_retries: int = 2
    context_budget_tokens: int = 6000

    def require(self, field: Literal["openai_api_key", "pinecone_api_key"]) -> str:
        """Return a secret's value, or raise a clear error if it is not set."""
        value = getattr(self, field)
        if value is None or not value.get_secret_value():
            raise MissingSettingError(
                f"{field.upper()} is not set. Add it to .env (see .env.example)."
            )
        return value.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
