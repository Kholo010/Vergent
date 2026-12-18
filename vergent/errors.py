"""Recognised external-API failures and short, actionable messages for them."""

from vergent.config import MissingSettingError

BILLING_URL = "https://platform.openai.com/settings/organization/billing/"


def describe_api_error(exc: BaseException) -> str | None:
    """One-line, actionable message for a known OpenAI/Pinecone failure; None if unknown."""
    import openai
    from pinecone import PineconeError, UnauthorizedError

    if isinstance(exc, MissingSettingError):
        return str(exc)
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


def is_external_api_error(exc: BaseException) -> bool:
    """True for failures of OpenAI/Pinecone or missing keys: safe to degrade around."""
    import openai
    from pinecone import PineconeError

    return isinstance(exc, MissingSettingError | openai.APIError | PineconeError)
