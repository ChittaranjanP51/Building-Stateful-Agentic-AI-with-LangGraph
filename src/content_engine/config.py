"""Application settings, loaded from environment variables and a local ``.env`` file."""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# LangSmith reads LANGSMITH_* straight from os.environ, so export .env into the
# process environment before anything builds an LLM or a graph.
load_dotenv()

ProviderName = Literal["groq", "openai", "demo"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider -----------------------------------------------------
    # "auto" picks whichever provider has a key (Groq first). "demo" needs no key
    # and answers with scripted responses, for trying the UI offline.
    llm_provider: Literal["auto", "groq", "openai", "demo"] = "auto"
    llm_temperature: float = 0.7
    llm_max_retries: int = 2

    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5.4-mini"
    # Any OpenAI-compatible server, e.g. Ollama (http://localhost:11434/v1) to run
    # Llama 3 locally, Azure OpenAI or OpenRouter.
    openai_base_url: str | None = None

    # --- Translation reviewer ---------------------------------------------
    # The model that back-translates and reviews a translation. Unset, the model that
    # translated checks its own work; set either one to use a different model.
    review_provider: ProviderName | None = None
    review_model: str | None = None

    @field_validator("review_provider", "review_model", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        return value or None  # REVIEW_PROVIDER= in .env means "unset"

    # --- Observability (LangSmith) ---------------------------------------
    langsmith_tracing: bool = False
    langsmith_project: str = "content-generation-engine"

    # --- Agents -----------------------------------------------------------
    chat_history_window: int = 20
    code_execution_enabled: bool = True
    code_exec_timeout_seconds: int = 15
    code_max_attempts: int = 3

    # --- API --------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @property
    def provider(self) -> ProviderName:
        """The provider to use when none is chosen explicitly."""
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.groq_api_key:
            return "groq"
        if self.openai_api_key:
            return "openai"
        return "groq"


@lru_cache
def get_settings() -> Settings:
    return Settings()
