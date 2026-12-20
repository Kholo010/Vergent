"""LLM access: structured (Pydantic) generation followed by citation validation."""

import logging
from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel

from vergent.config import Settings, get_settings
from vergent.errors import describe_api_error, is_external_api_error
from vergent.generation.citations import check_citations, unsupported_items
from vergent.generation.context import Context
from vergent.generation.prompts import SYSTEM

log = logging.getLogger(__name__)


class LLMClient(Protocol):
    def generate[T: BaseModel](self, output_cls: type[T], system: str, user: str) -> T: ...


class OpenAIClient:
    """OpenAI chat model through LlamaIndex, returning a validated Pydantic object."""

    def __init__(self, settings: Settings | None = None) -> None:
        from llama_index.llms.openai import OpenAI

        settings = settings or get_settings()
        self._llm = OpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.require("openai_api_key"),
            max_retries=settings.llm_max_retries,
        )

    def generate[T: BaseModel](self, output_cls: type[T], system: str, user: str) -> T:
        from llama_index.core.llms import ChatMessage

        response = self._llm.as_structured_llm(output_cls).chat(
            [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]
        )
        raw = response.raw
        return raw if isinstance(raw, output_cls) else output_cls.model_validate(raw)


@lru_cache(maxsize=1)
def default_llm() -> OpenAIClient:
    return OpenAIClient()


class GenerationResult[T: BaseModel](BaseModel):
    output: T | None
    warnings: list[str]


def generate_cited[T: BaseModel](
    output_cls: type[T],
    prompt: str,
    context: Context,
    llm: LLMClient | None = None,
) -> GenerationResult[T]:
    """Generate ``output_cls`` from ``prompt`` and validate its citations against ``context``.

    External-API failures (no key, no credits, rate limits) do not raise: the result has
    ``output=None`` and a warning, so callers can still show their deterministic parts.
    """
    warnings: list[str] = []
    if context.dropped_chunks:
        warnings.append(
            f"{context.dropped_chunks} lower-ranked evidence chunk(s) left out to fit the "
            "context budget."
        )
    try:
        client = llm or default_llm()
        output = client.generate(output_cls, SYSTEM, prompt)
    except Exception as exc:
        if not is_external_api_error(exc):
            raise
        message = f"AI narrative unavailable: {describe_api_error(exc) or exc}"
        log.warning(message)
        return GenerationResult[T](output=None, warnings=[*warnings, message])

    checked = check_citations(output, context.sources.keys())
    if unsupported := unsupported_items(checked):
        warnings.append(
            f"{len(unsupported)} item(s) have no valid citation and are marked unsupported."
        )
    return GenerationResult[T](output=checked, warnings=warnings)
