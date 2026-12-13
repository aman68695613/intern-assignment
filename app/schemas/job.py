"""Normalized job posting and batch evidence extraction schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.hiring import normalize_country_code

SalaryPeriod = Literal["annual", "monthly", "weekly", "hourly", "unknown"]


class JobPosting(BaseModel):
    """Normalized job posting retrieved from an external jobs provider."""

    posting_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    employer: str = "Unknown"
    location: str = "Unspecified"
    country: str = "us"
    description: str = ""
    posting_date: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    salary_is_predicted: bool = False
    employment_type: str | None = None
    source_url: str | None = None
    source_provider: str = "adzuna"
    collected_at: str
    query_tag: str | None = None

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: str) -> str:
        return normalize_country_code(v)


class PostingExtraction(BaseModel):
    """Structured semantic evidence extracted for a single job posting."""

    posting_id: str
    is_relevant: bool
    relevance_reason: str
    normalized_title_family: str
    employer_name: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    explicit_salary_min: float | None = None
    explicit_salary_max: float | None = None
    explicit_salary_currency: str | None = None
    explicit_salary_period: SalaryPeriod = "unknown"
    compensation_ambiguity: str | None = None
    observations: list[str] = Field(default_factory=list)


class BatchExtractionOutput(BaseModel):
    """Structured LLM output for a single batch of postings."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class BatchAnalysis(BaseModel):
    """Persisted batch execution record including status and extracted evidence."""

    batch_id: str
    posting_ids: list[str] = Field(default_factory=list)
    extractions: list[PostingExtraction] = Field(default_factory=list)
    status: Literal["ok", "failed"] = "ok"
    error_message: str | None = None
