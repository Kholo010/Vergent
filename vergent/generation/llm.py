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


def chat_model(settings: Settings | None = None):
    from langchain_openai import ChatOpenAI

    settings = settings or get_settings()
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.require("openai_api_key"),
        max_retries=settings.llm_max_retries,
        timeout=60,
    )


class OpenAIClient:
    """Structured generation for the standalone forms."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._llm = chat_model(settings)

    def generate[T: BaseModel](self, output_cls: type[T], system: str, user: str) -> T:
        model = self._llm.with_structured_output(output_cls, method="function_calling")
        return output_cls.model_validate(model.invoke([("system", system), ("human", user)]))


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
