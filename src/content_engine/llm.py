"""LLM factory: the only module that knows about specific providers.

Every graph receives a ``BaseChatModel``, so switching between Groq, OpenAI (or any
OpenAI-compatible server such as Ollama) and the offline demo model is a setting,
not a code change.
"""

from dataclasses import dataclass

import groq
import openai
from langchain_core.language_models import BaseChatModel

from content_engine.config import ProviderName, get_settings


@dataclass(frozen=True)
class ProviderInfo:
    label: str
    models: dict[str, str]  # model ID -> short description
    key_env: str | None  # environment variable holding the API key
    key_url: str | None  # where to get a key


PROVIDERS: dict[ProviderName, ProviderInfo] = {
    "groq": ProviderInfo(
        label="Groq",
        # Groq retired its Llama 3.x and Llama 4 chat models for free/developer tiers in
        # 2026 (llama-3.3-70b-versatile and llama-3.1-8b-instant shut down 2026-08-16).
        # The Llama IDs stay listed for accounts that still have access to them.
        models={
            "openai/gpt-oss-120b": "GPT-OSS 120B (production)",
            "openai/gpt-oss-20b": "GPT-OSS 20B (production, faster)",
            "qwen/qwen3.8-27b": "Qwen 3.8 27B (preview)",
            "llama-3.3-70b-versatile": "Llama 3.3 70B (retired on free/dev tiers)",
            "llama-3.1-8b-instant": "Llama 3.1 8B (retired on free/dev tiers)",
        },
        key_env="GROQ_API_KEY",
        key_url="https://console.groq.com/keys",
    ),
    "openai": ProviderInfo(
        label="OpenAI",
        models={
            "gpt-5.4-mini": "GPT-5.4 mini (fast, low cost)",
            "gpt-5.6-terra": "GPT-5.6 Terra (balanced)",
        },
        key_env="OPENAI_API_KEY",
        key_url="https://platform.openai.com/api-keys",
    ),
    "demo": ProviderInfo(
        label="Demo",
        models={"demo": "Scripted responses, no API key"},
        key_env=None,
        key_url=None,
    ),
}

# Exceptions the API and UI turn into readable errors.
PROVIDER_STATUS_ERRORS: tuple[type[Exception], ...] = (groq.APIStatusError, openai.APIStatusError)
PROVIDER_CONNECTION_ERRORS: tuple[type[Exception], ...] = (
    groq.APIConnectionError,
    openai.APIConnectionError,
)


class MissingAPIKeyError(RuntimeError):
    """Raised when the selected provider has no API key configured."""


def default_model(provider: ProviderName) -> str:
    settings = get_settings()
    return {"groq": settings.groq_model, "openai": settings.openai_model, "demo": "demo"}[provider]


def get_llm(
    provider: ProviderName | None = None,
    model: str | None = None,
    temperature: float | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Build a chat model. Arguments override the values from settings."""
    settings = get_settings()
    provider = provider or settings.provider
    model = model or default_model(provider)
    temperature = settings.llm_temperature if temperature is None else temperature

    if provider == "demo":
        from content_engine.demo_llm import DemoChatModel

        return DemoChatModel()

    if provider == "groq":
        key = api_key or _secret(settings.groq_api_key)
        if not key:
            raise MissingAPIKeyError(_missing_key_message("groq"))
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model, temperature=temperature, api_key=key, max_retries=settings.llm_max_retries
        )

    if provider == "openai":
        key = api_key or _secret(settings.openai_api_key)
        if not key:
            raise MissingAPIKeyError(_missing_key_message("openai"))
        from langchain_openai import ChatOpenAI

        # GPT-5 reasoning models accept only the default temperature; ChatOpenAI
        # drops other values for them automatically.
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=key,
            base_url=settings.openai_base_url or None,  # empty in .env means "unset"
            max_retries=settings.llm_max_retries,
        )

    raise ValueError(f"Unknown LLM provider: {provider!r}")


def review_choice(
    provider: ProviderName | None = None, model: str | None = None, api_key: str | None = None
) -> tuple[ProviderName, str, str | None]:
    """Provider, model and API key of the translation reviewer, given the writer's.

    REVIEW_PROVIDER and REVIEW_MODEL pick a different model, so the model that translated
    isn't the only one checking its work. Without them, the writer's model reviews.
    """
    settings = get_settings()
    provider = provider or settings.provider
    if settings.review_provider and settings.review_provider != provider:
        provider, model, api_key = settings.review_provider, None, None
    return provider, settings.review_model or model or default_model(provider), api_key


def get_review_llm(
    provider: ProviderName | None = None, model: str | None = None, api_key: str | None = None
) -> BaseChatModel:
    """The translation reviewer's model, at temperature 0 so its verdict is repeatable."""
    provider, model, api_key = review_choice(provider, model, api_key)
    try:
        return get_llm(provider=provider, model=model, temperature=0, api_key=api_key)
    except MissingAPIKeyError:
        if provider != get_settings().review_provider:
            raise
        raise MissingAPIKeyError(missing_review_key_message(provider)) from None


def missing_review_key_message(provider: ProviderName) -> str:
    info = PROVIDERS[provider]
    return (
        f"The translation reviewer uses {info.label} (REVIEW_PROVIDER), but {info.key_env} is "
        f"not set. Add it to your .env file (get one at {info.key_url}), or remove "
        "REVIEW_PROVIDER so the model that translates also reviews."
    )


def _secret(value) -> str | None:
    return value.get_secret_value() if value else None


def _missing_key_message(provider: ProviderName) -> str:
    info = PROVIDERS[provider]
    return (
        f"{info.key_env} is not set. Add it to your .env file (get one at {info.key_url}), "
        "or set LLM_PROVIDER to a provider you have a key for."
    )
