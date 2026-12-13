"""Market statistics, structured brief, and API run-state schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.hiring import Clarification, SearchAttemptRecord, SearchPlan
from app.schemas.job import SalaryPeriod

ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
RunStatus = Literal[
    "running",
    "awaiting_clarification",
    "awaiting_plan_approval",
    "completed",
    "completed_with_warnings",
    "needs_input",
    "failed",
    "cancelled",
]


class SkillStat(BaseModel):
    """Aggregated frequency statistics for a canonical skill."""

    skill: str
    posting_count: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)
    required_count: int = Field(default=0, ge=0)
    preferred_count: int = Field(default=0, ge=0)
    supporting_posting_ids: list[str] = Field(default_factory=list)


class CountItem(BaseModel):
    """Name-count pair for title, employer, or geographic distributions."""

    name: str
    count: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)


class CompensationStats(BaseModel):
    """Deterministic compensation statistics normalized to annual target currency."""

    target_currency: str
    target_period: Literal["annual"] = "annual"
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    disclosed_count: int = Field(default=0, ge=0)
    disclosure_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    usable_disclosed_count: int = Field(default=0, ge=0)
    predicted_excluded_count: int = Field(default=0, ge=0)
    predicted_median: float | None = None
    excluded_incompatible_count: int = Field(default=0, ge=0)
    exclusion_reasons: list[str] = Field(default_factory=list)
    methodology_notes: list[str] = Field(default_factory=list)
    fx_provenance: str | None = None


class DemandStats(BaseModel):
    """Deterministic demand and coverage statistics."""

    api_reported_max_count: int | None = None
    raw_fetched_count: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    excluded_irrelevant_count: int = Field(default=0, ge=0)
    unique_relevant_count: int = Field(default=0, ge=0)
    analyzed_relevant_count: int = Field(default=0, ge=0)
    posted_last_7_days: int = Field(default=0, ge=0)
    posted_last_7_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    posted_last_14_days: int = Field(default=0, ge=0)
    posted_last_14_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    unique_employers_count: int = Field(default=0, ge=0)
    top_employers: list[CountItem] = Field(default_factory=list)
    title_distribution: list[CountItem] = Field(default_factory=list)
    location_distribution: list[CountItem] = Field(default_factory=list)


class MarketStatistics(BaseModel):
    """Combined deterministic market statistics."""

    demand: DemandStats
    compensation: CompensationStats
    top_skills: list[SkillStat] = Field(default_factory=list)
    demand_confidence: ConfidenceTag
    compensation_confidence: ConfidenceTag
    skills_confidence: ConfidenceTag
    failed_batches_count: int = Field(default=0, ge=0)
    total_batches_count: int = Field(default=0, ge=0)


class EvidenceReference(BaseModel):
    """Traceable reference to a retrieved job posting."""

    posting_id: str
    title: str | None = None
    employer: str | None = None
    source_url: str | None = None
    excerpt: str | None = None


class MarketInsight(BaseModel):
    """Evidence-backed market insight with explicit confidence and denominator."""

    dimension: str
    finding: str
    confidence: ConfidenceTag
    supporting_postings: int = Field(ge=0)
    denominator: int = Field(ge=0)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    caveat: str | None = None


class Recommendations(BaseModel):
    """Actionable recruiting recommendations grounded in market evidence."""

    suggested_job_title: str
    suggested_salary_min: float | None = None
    suggested_salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod | None = None
    salary_rationale: str | None = None
    top_skills_to_lead: list[str] = Field(default_factory=list)
    recruiting_recommendations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_salary_range(self) -> Recommendations:
        if (
            self.suggested_salary_min is not None
            and self.suggested_salary_max is not None
            and self.suggested_salary_min > self.suggested_salary_max
        ):
            raise ValueError("suggested_salary_min cannot exceed suggested_salary_max")
        return self


class HiringOutlook(BaseModel):
    """Directional posting-side hiring outlook assessment."""

    label: HiringOutlookLabel
    confidence: ConfidenceTag
    reason: str
    uncertainty_disclosure: str
    is_directional_posting_side: bool = True


class RunNotes(BaseModel):
    """Full audit trail and methodology disclosure for a scout run."""

    original_request: str
    clarifications: list[Clarification] = Field(default_factory=list)
    search_plan: SearchPlan | None = None
    search_attempts: list[SearchAttemptRecord] = Field(default_factory=list)
    raw_postings_count: int = 0
    duplicate_postings_count: int = 0
    excluded_postings_count: int = 0
    unique_relevant_postings_count: int = 0
    analyzed_postings_count: int = 0
    failed_batches_count: int = 0
    exclusions_summary: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_source: str = "Adzuna Jobs API"
    collection_timestamp: str
    failures_and_warnings: list[str] = Field(default_factory=list)
    data_quality_limitations: list[str] = Field(default_factory=list)
    is_deterministic_fallback: bool = False


class BriefNarrative(BaseModel):
    """Structured LLM output for the market brief narrative sections."""

    executive_summary: str
    insights: list[MarketInsight] = Field(min_length=1)
    recommendations: Recommendations


class MarketBrief(BaseModel):
    """Final validated talent market brief shared with customers."""

    role: str
    location: str
    country_code: str
    executive_summary: str
    statistics: MarketStatistics
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class RunStateView(BaseModel):
    """Serialized state snapshot returned by API and frontend layers."""

    thread_id: str
    status: RunStatus
    current_stage: str
    pending_interrupt: dict[str, Any] | None = None
    search_plan: SearchPlan | None = None
    final_brief: MarketBrief | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    needs_input_reason: str | None = None
