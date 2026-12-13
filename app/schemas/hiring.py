"""Hiring intake, clarification, search plan, and preference schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.config import SUPPORTED_ADZUNA_COUNTRIES

WorkArrangement = Literal["onsite", "hybrid", "remote", "flexible", "unspecified"]


def normalize_country_code(value: str | None) -> str:
    """Normalize common country aliases to supported 2-letter Adzuna country codes."""
    code = (value or "us").strip().lower()
    aliases = {"uk": "gb", "usa": "us", "united states": "us", "india": "in", "germany": "de"}
    code = aliases.get(code, code)
    if code not in SUPPORTED_ADZUNA_COUNTRIES:
        raise ValueError(
            f"Unsupported Adzuna country code '{value}'. "
            f"Supported: {sorted(SUPPORTED_ADZUNA_COUNTRIES)}"
        )
    return code


class HiringRequest(BaseModel):
    """Normalized hiring request extracted from natural-language input."""

    raw_request: str
    normalized_role: str | None = None
    location: str | None = None
    country_code: str = "us"
    seniority: str | None = None
    work_arrangement: WorkArrangement = "unspecified"
    preferred_currency: str | None = None
    is_ambiguous: bool = False
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, v: str) -> str:
        return normalize_country_code(v)

    @field_validator("preferred_currency")
    @classmethod
    def normalize_currency(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        return v.strip().upper()


class IntakeAssessment(BaseModel):
    """Structured LLM output for intake extraction and ambiguity evaluation."""

    normalized_role: str | None = Field(
        default=None,
        description="Specific target job role if unambiguous, else null.",
    )
    location: str | None = Field(
        default=None,
        description="Target city, state, region, or 'remote' if specified.",
    )
    country_code: str = Field(
        default="us",
        description="Two-letter lowercase Adzuna country code (e.g. 'us', 'gb', 'in').",
    )
    seniority: str | None = Field(
        default=None,
        description="Experience level if specified (e.g. Junior, Mid-level, Senior, Staff).",
    )
    work_arrangement: WorkArrangement = "unspecified"
    preferred_currency: str | None = Field(
        default=None,
        description="3-letter ISO currency code if explicitly requested or implied by country.",
    )
    is_ambiguous: bool = Field(
        description="True only if critical fields (specific role or actionable location) are genuinely ambiguous."
    )
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, v: str) -> str:
        return normalize_country_code(v)


class Clarification(BaseModel):
    """Recorded human-in-the-loop clarification round."""

    round_number: int = Field(ge=1)
    questions: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    is_sufficient: bool = True


class SearchPlan(BaseModel):
    """Structured search specification and retry constraints."""

    primary_title: str = Field(min_length=2)
    title_variants: list[str] = Field(default_factory=list)
    location: str = Field(min_length=1)
    country_code: str
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=1, le=500)
    min_relevant_postings: int = Field(default=30, ge=1, le=500)
    filters: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    broadening_reason: str | None = None
    revision: int = Field(default=1, ge=1)

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, v: str) -> str:
        return normalize_country_code(v)


class SearchPlanApprovalResponse(BaseModel):
    """Validated user response for optional search plan approval interrupt."""

    action: Literal["approve", "edit", "cancel"]
    primary_title: str | None = None
    title_variants: list[str] | None = None
    location: str | None = None
    max_days_old: int | None = Field(default=None, ge=1, le=365)
    target_postings: int | None = Field(default=None, ge=1, le=500)
    filters: dict[str, Any] | None = None


class SearchAttemptRecord(BaseModel):
    """Execution record for a single jobs API search request."""

    attempt_number: int = Field(ge=1)
    query_title: str
    location: str
    country_code: str
    page: int = Field(ge=1)
    max_days_old: int = Field(ge=1)
    api_reported_count: int | None = None
    fetched_count: int = Field(default=0, ge=0)
    new_unique_count: int = Field(default=0, ge=0)
    status: Literal["ok", "partial", "error"] = "ok"
    error_message: str | None = None
    broadening_reason: str | None = None
    timestamp: str


class UserPreferences(BaseModel):
    """Cross-thread user preferences stored in LangGraph InMemoryStore."""

    user_id: str = "default"
    default_currency: str | None = None
    preferred_location: str | None = None
    enable_plan_approval: bool | None = None
