"""Centralized application settings and LLM initialization."""

from __future__ import annotations

import json
import os
from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_ADZUNA_COUNTRIES: frozenset[str] = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "sg",
        "us",
        "za",
    }
)

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}


class ModelConfigurationError(RuntimeError):
    """Raised when the configured LLM provider or credentials are invalid."""


class Settings(BaseSettings):
    """Typed runtime settings for TalentScout AI."""

    # LLM settings
    llm_provider: str = Field(default="google")
    llm_model: str = Field(default="gemini-3.5-flash")
    llm_fallback_model: str | None = Field(default=None)
    google_api_key: SecretStr | None = Field(default=None)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    # Job Provider ("adzuna" or "public" for no-key Remotive + Arbeitnow fallback)
    job_provider: str = Field(default="adzuna")

    # Adzuna API settings
    adzuna_app_id: SecretStr | None = Field(default=None)
    adzuna_app_key: SecretStr | None = Field(default=None)
    adzuna_base_url: str = Field(default="https://api.adzuna.com/v1/api")
    adzuna_timeout_seconds: float = Field(default=15.0, gt=0.0)
    adzuna_results_per_page: int = Field(default=50, ge=1, le=50)

    # Search & collection bounds
    target_postings: int = Field(default=100, ge=1, le=500)
    min_relevant_postings: int = Field(default=30, ge=1, le=500)
    max_search_retries: int = Field(default=2, ge=0, le=5)
    max_tool_calls: int = Field(default=15, ge=1, le=50)
    default_max_days_old: int = Field(default=30, ge=1, le=365)

    # Batch analysis settings
    batch_size: int = Field(default=40, ge=1, le=100)
    max_batch_concurrency: int = Field(default=3, ge=1, le=10)
    max_batch_chars: int = Field(default=45000, ge=2000, le=200000)

    # Human-in-the-loop settings
    enable_plan_approval: bool = Field(default=False)
    max_clarification_rounds: int = Field(default=2, ge=1, le=5)

    # Deterministic confidence thresholds (engineering heuristics)
    demand_high_min_postings: int = Field(default=60, ge=1)
    demand_medium_min_postings: int = Field(default=20, ge=1)
    comp_high_min_salaries: int = Field(default=30, ge=1)
    comp_medium_min_salaries: int = Field(default=10, ge=1)

    # Optional explicit FX rates JSON: e.g. {"GBP_USD": 1.27, "EUR_USD": 1.08}
    fx_rates_json: str = Field(default="{}")
    fx_rates_as_of: str | None = Field(default=None)

    # Optional LangSmith tracing
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: SecretStr | None = Field(default=None)
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")
    langsmith_agent_id: str | None = Field(default=None)
    langsmith_agent_environment: str = Field(default="local")
    langsmith_workspace_id: str | None = Field(default=None)
    langsmith_project: str | None = Field(default=None)

    # Backend logging
    log_level: str = Field(default="INFO")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def parsed_fx_rates(self) -> dict[str, float]:
        """Parse configured FX conversion rates keyed as FROM_TO (e.g. GBP_USD)."""
        try:
            raw = json.loads(self.fx_rates_json or "{}")
        except json.JSONDecodeError:
            return {}
        if not isinstance(raw, dict):
            return {}
        rates: dict[str, float] = {}
        for key, value in raw.items():
            if isinstance(key, str) and isinstance(value, (int, float)) and value > 0:
                rates[key.upper()] = float(value)
        return rates

    def configure_langsmith(self) -> None:
        """Apply LangSmith tracing environment variables only when explicitly enabled."""
        if not (self.langsmith_tracing and self.langsmith_api_key):
            return
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint.strip()
        if self.langsmith_workspace_id:
            os.environ["LANGSMITH_WORKSPACE_ID"] = self.langsmith_workspace_id.strip()

        if self.langsmith_agent_id:
            os.environ["LANGSMITH_AGENT_ID"] = self.langsmith_agent_id.strip()
            os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = (
                self.langsmith_agent_environment.strip() or "local"
            )
            # Agent addressing cannot be combined with legacy project env vars.
            for legacy_key in ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGCHAIN_SESSION"):
                os.environ.pop(legacy_key, None)
        elif self.langsmith_project:
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project.strip()


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.configure_langsmith()
    return settings


def get_chat_model(
    settings: Settings | None = None,
    *,
    model_name: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Initialize the configured LangChain chat model."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()
    chosen_model = model_name or cfg.llm_model
    chosen_temp = cfg.llm_temperature if temperature is None else temperature

    if provider == "google":
        if not cfg.google_api_key or not cfg.google_api_key.get_secret_value().strip():
            raise ModelConfigurationError(
                "GOOGLE_API_KEY is not configured. Set it in .env before calling the LLM."
            )
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=cfg.google_api_key.get_secret_value(),
            temperature=chosen_temp,
            max_retries=2,
            timeout=60,
        )

    raise ModelConfigurationError(
        f"Unsupported LLM_PROVIDER '{cfg.llm_provider}'. Supported providers: ['google']."
    )
