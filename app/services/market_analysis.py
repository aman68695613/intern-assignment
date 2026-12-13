"""Deterministic deduplication, relevance filtering, demand/confidence stats, and hiring outlook."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.config import Settings
from app.schemas.hiring import SearchAttemptRecord
from app.schemas.job import BatchAnalysis, JobPosting, PostingExtraction
from app.schemas.market_brief import (
    ConfidenceTag,
    CountItem,
    DemandStats,
    HiringOutlook,
    MarketStatistics,
)
from app.utils.salary import compute_compensation_stats
from app.utils.skills import aggregate_skills

_LEGAL_SUFFIXES = re.compile(
    r"\b(inc|incorporated|llc|ltd|limited|corp|corporation|pvt|private|plc|gmbh|co)\b\.?",
    re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE = re.compile(r"\s+")
_ROLE_STOPWORDS = frozenset(
    {
        "senior",
        "sr",
        "junior",
        "jr",
        "mid",
        "level",
        "lead",
        "principal",
        "staff",
        "associate",
        "intern",
        "i",
        "ii",
        "iii",
        "remote",
        "hybrid",
        "onsite",
        "the",
        "and",
        "for",
        "with",
        "in",
    }
)


def _normalize_text(value: str) -> str:
    return _WHITESPACE.sub(" ", _NON_ALNUM.sub(" ", value.lower())).strip()


def _normalize_employer(employer: str) -> str:
    return _normalize_text(_LEGAL_SUFFIXES.sub("", employer.lower()))


def _token_set(text: str) -> set[str]:
    return {tok for tok in _normalize_text(text).split() if len(tok) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_posting_relevant_heuristic(
    posting: JobPosting,
    target_role: str,
    title_variants: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Conservative deterministic relevance check to catch clearly unrelated postings."""
    core_tokens: set[str] = set()
    for cand in [target_role, *(title_variants or [])]:
        for tok in _normalize_text(cand).split():
            if tok not in _ROLE_STOPWORDS and len(tok) > 1:
                core_tokens.add(tok)
    if not core_tokens:
        return True, None

    title_norm = _normalize_text(posting.title)
    combined_tokens = set(f"{title_norm} {_normalize_text(posting.description[:600])}".split())
    if not (core_tokens & combined_tokens):
        return False, f"No overlap with target role keywords ({sorted(core_tokens)})"

    if "software" in core_tokens and "software" not in combined_tokens:
        software_signals = {
            "python",
            "java",
            "javascript",
            "typescript",
            "golang",
            "backend",
            "frontend",
            "fullstack",
            "api",
            "microservices",
            "cloud",
            "developer",
        }
        if not (software_signals & combined_tokens):
            return False, "Missing software engineering signals in title or description"

    if (
        "data" in core_tokens
        and "analyst" in core_tokens
        and "data" not in title_norm
        and "analyst" not in title_norm
        and "analytics" not in title_norm
        and "bi" not in title_norm.split()
    ):
        return False, "Posting title does not indicate an analytics/data role"

    return True, None


@dataclass(frozen=True)
class DedupeResult:
    """Outcome of deduplicating and filtering raw retrieved postings."""

    relevant_postings: list[JobPosting]
    raw_count: int
    duplicate_count: int
    excluded_count: int
    relevant_count: int
    exclusion_reasons: list[str]


def deduplicate_and_filter_postings(
    postings: list[JobPosting],
    *,
    target_role: str,
    title_variants: list[str] | None = None,
) -> DedupeResult:
    """Deduplicate by provider ID first, then conservative content fingerprint, then filter."""
    seen_ids: set[str] = set()
    fingerprint_buckets: dict[tuple[str, str, str], list[tuple[JobPosting, set[str]]]] = {}
    unique_postings: list[JobPosting] = []
    duplicate_count = 0

    for posting in postings:
        if posting.posting_id in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(posting.posting_id)

        fp_key = (
            _normalize_employer(posting.employer),
            _normalize_text(posting.title),
            _normalize_text(posting.location),
        )
        desc_tokens = _token_set(posting.description)

        is_dup = False
        for existing_posting, existing_tokens in fingerprint_buckets.get(fp_key, []):
            # Require high description overlap so distinct openings at the same company aren't merged.
            if (
                (not desc_tokens and not existing_tokens)
                or (
                    desc_tokens
                    and existing_tokens
                    and _jaccard(desc_tokens, existing_tokens) >= 0.78
                )
            ) and (
                posting.salary_min == existing_posting.salary_min
                and posting.salary_max == existing_posting.salary_max
            ):
                is_dup = True
                break

        if is_dup:
            duplicate_count += 1
            continue

        fingerprint_buckets.setdefault(fp_key, []).append((posting, desc_tokens))
        unique_postings.append(posting)

    relevant: list[JobPosting] = []
    excluded_count = 0
    exclusion_reasons: list[str] = []
    for posting in unique_postings:
        ok, reason = is_posting_relevant_heuristic(posting, target_role, title_variants)
        if ok:
            relevant.append(posting)
        else:
            excluded_count += 1
            if reason and len(exclusion_reasons) < 15:
                exclusion_reasons.append(f"{posting.posting_id} ({posting.title}): {reason}")

    return DedupeResult(
        relevant_postings=relevant,
        raw_count=len(postings),
        duplicate_count=duplicate_count,
        excluded_count=excluded_count,
        relevant_count=len(relevant),
        exclusion_reasons=exclusion_reasons,
    )


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _top_counts(counter: Counter[str], total: int, limit: int = 8) -> list[CountItem]:
    if total <= 0:
        return []
    return [
        CountItem(name=name, count=count, percentage=round((count / total) * 100.0, 1))
        for name, count in counter.most_common(limit)
    ]


def merge_batch_analyses(
    batches: list[BatchAnalysis],
) -> tuple[dict[str, PostingExtraction], int, list[str]]:
    """Merge parallel batch outputs globally by posting_id and surface failed batches."""
    extractions_by_id: dict[str, PostingExtraction] = {}
    failed_count = 0
    failed_notes: list[str] = []

    for batch in batches:
        if batch.status == "failed":
            failed_count += 1
            failed_notes.append(
                f"Batch {batch.batch_id} ({len(batch.posting_ids)} postings) failed: "
                f"{batch.error_message or 'Unknown error'}"
            )
            continue
        for ext in batch.extractions:
            if ext.posting_id not in extractions_by_id:
                extractions_by_id[ext.posting_id] = ext

    return extractions_by_id, failed_count, failed_notes


def compute_demand_confidence(
    *,
    supporting_postings: int,
    analyzed_postings: int,
    failed_batches_count: int,
    total_batches_count: int,
    settings: Settings,
) -> ConfidenceTag:
    """Deterministic engineering heuristic for demand and skills confidence."""
    if supporting_postings <= 0 or analyzed_postings <= 0:
        return "Low"
    coverage = analyzed_postings / supporting_postings
    failure_ratio = failed_batches_count / total_batches_count if total_batches_count > 0 else 0.0
    if failure_ratio >= 0.5 or coverage < 0.5:
        return "Low"
    if (
        supporting_postings >= settings.demand_high_min_postings
        and coverage >= 0.8
        and failure_ratio <= 0.1
    ):
        return "High"
    if supporting_postings >= settings.demand_medium_min_postings:
        return "Medium"
    return "Low"


def compute_compensation_confidence(
    *,
    usable_salaries: int,
    disclosure_rate_pct: float,
    failed_batches_count: int,
    total_batches_count: int,
    settings: Settings,
) -> ConfidenceTag:
    """Deterministic engineering heuristic for compensation confidence."""
    failure_ratio = failed_batches_count / total_batches_count if total_batches_count > 0 else 0.0
    if usable_salaries < settings.comp_medium_min_salaries or failure_ratio >= 0.5:
        return "Low"
    if (
        usable_salaries >= settings.comp_high_min_salaries
        and disclosure_rate_pct >= 25.0
        and failure_ratio <= 0.15
    ):
        return "High"
    return "Medium"


def compute_hiring_outlook(*, stats: MarketStatistics, role: str) -> HiringOutlook:
    """Transparent posting-side proxy hiring outlook with uncertainty disclosure."""
    demand = stats.demand
    unique_count = demand.unique_relevant_count
    employer_count = demand.unique_employers_count
    role_lower = role.lower()
    disclosure = (
        "Directional indicator based solely on posting-side demand signals; job advertisements "
        "do not measure active candidate supply, applicant quality, or actual time-to-hire."
    )

    if unique_count < 10 or demand.analyzed_relevant_count < 5:
        return HiringOutlook(
            label="Competitive",
            confidence="Low",
            reason=(
                "Actual market competitiveness cannot be reliably determined from the limited "
                f"available posting sample ({unique_count} unique relevant postings)."
            ),
            uncertainty_disclosure=disclosure,
        )

    is_senior_or_niche = any(
        tok in role_lower
        for tok in ("senior", "staff", "principal", "lead", "architect", "security", "ml", "ai")
    )
    high_skill_concentration = sum(1 for s in stats.top_skills if s.percentage >= 40.0) >= 4
    broad_employer_competition = employer_count >= 15 and unique_count >= 40

    if (is_senior_or_niche and employer_count >= 10 and unique_count >= 25) or (
        broad_employer_competition and high_skill_concentration
    ):
        return HiringOutlook(
            label="Hard to fill",
            confidence=stats.demand_confidence,
            reason=(
                f"Observed {unique_count} relevant postings across {employer_count} distinct "
                "employers with elevated multi-skill specialization."
            ),
            uncertainty_disclosure=disclosure,
        )

    if unique_count >= 20 and employer_count < 12 and not is_senior_or_niche:
        return HiringOutlook(
            label="Favourable",
            confidence=stats.demand_confidence,
            reason=(
                f"Observed {unique_count} relevant postings concentrated across {employer_count} "
                "employers without broad cross-employer bidding pressure."
            ),
            uncertainty_disclosure=disclosure,
        )

    return HiringOutlook(
        label="Competitive",
        confidence=stats.demand_confidence,
        reason=(
            f"Active employer demand across {employer_count} organizations ({unique_count} unique "
            "relevant postings) indicates competing active requisitions."
        ),
        uncertainty_disclosure=disclosure,
    )


def compute_market_statistics(
    *,
    relevant_postings: list[JobPosting],
    batches: list[BatchAnalysis],
    search_attempts: list[SearchAttemptRecord],
    raw_fetched_count: int,
    duplicate_count: int,
    pre_excluded_count: int,
    target_currency: str,
    settings: Settings,
    reference_time: datetime | None = None,
) -> tuple[MarketStatistics, list[str], list[JobPosting]]:
    """Combine batch extractions and postings into deterministic MarketStatistics."""
    extractions_by_id, failed_batches_count, failed_notes = merge_batch_analyses(batches)

    final_relevant_postings: list[JobPosting] = []
    llm_excluded_count = 0
    for posting in relevant_postings:
        ext = extractions_by_id.get(posting.posting_id)
        if ext is not None and not ext.is_relevant:
            llm_excluded_count += 1
            continue
        final_relevant_postings.append(posting)

    analyzed_relevant_postings = [
        p for p in final_relevant_postings if p.posting_id in extractions_by_id
    ]
    analyzed_relevant_extractions = [
        extractions_by_id[p.posting_id] for p in analyzed_relevant_postings
    ]

    ref_dt = reference_time or datetime.now(UTC)
    cutoff_7d = ref_dt - timedelta(days=7)
    cutoff_14d = ref_dt - timedelta(days=14)
    recent_7d = 0
    recent_14d = 0

    employer_counter: Counter[str] = Counter()
    title_counter: Counter[str] = Counter()
    location_counter: Counter[str] = Counter()

    for posting in final_relevant_postings:
        ext = extractions_by_id.get(posting.posting_id)
        employer_name = (
            ext.employer_name.strip() if ext and ext.employer_name.strip() else posting.employer
        )
        title_family = (
            ext.normalized_title_family.strip()
            if ext and ext.normalized_title_family.strip()
            else posting.title
        )
        if employer_name and employer_name.lower() != "unknown":
            employer_counter[employer_name] += 1
        title_counter[title_family] += 1
        location_counter[posting.location] += 1

        posted_dt = _parse_iso_dt(posting.posting_date)
        if posted_dt is not None:
            if posted_dt >= cutoff_7d:
                recent_7d += 1
            if posted_dt >= cutoff_14d:
                recent_14d += 1

    unique_relevant_count = len(final_relevant_postings)
    analyzed_relevant_count = len(analyzed_relevant_postings)
    reported_counts = [
        att.api_reported_count for att in search_attempts if att.api_reported_count is not None
    ]

    demand = DemandStats(
        api_reported_max_count=max(reported_counts) if reported_counts else None,
        raw_fetched_count=raw_fetched_count,
        duplicate_count=duplicate_count,
        excluded_irrelevant_count=pre_excluded_count + llm_excluded_count,
        unique_relevant_count=unique_relevant_count,
        analyzed_relevant_count=analyzed_relevant_count,
        posted_last_7_days=recent_7d,
        posted_last_7_days_pct=(
            round((recent_7d / unique_relevant_count) * 100.0, 1)
            if unique_relevant_count > 0
            else 0.0
        ),
        posted_last_14_days=recent_14d,
        posted_last_14_days_pct=(
            round((recent_14d / unique_relevant_count) * 100.0, 1)
            if unique_relevant_count > 0
            else 0.0
        ),
        unique_employers_count=len(employer_counter),
        top_employers=_top_counts(employer_counter, unique_relevant_count),
        title_distribution=_top_counts(title_counter, unique_relevant_count),
        location_distribution=_top_counts(location_counter, unique_relevant_count),
    )

    compensation = compute_compensation_stats(
        final_relevant_postings,
        target_currency=target_currency,
        extractions_by_id=extractions_by_id,
        fx_rates=settings.parsed_fx_rates(),
        fx_rates_as_of=settings.fx_rates_as_of,
    )
    top_skills = aggregate_skills(
        analyzed_relevant_extractions,
        analyzed_relevant_count=analyzed_relevant_count,
    )
    total_batches = len(batches)
    demand_conf = compute_demand_confidence(
        supporting_postings=unique_relevant_count,
        analyzed_postings=analyzed_relevant_count,
        failed_batches_count=failed_batches_count,
        total_batches_count=total_batches,
        settings=settings,
    )
    comp_conf = compute_compensation_confidence(
        usable_salaries=compensation.usable_disclosed_count,
        disclosure_rate_pct=compensation.disclosure_rate_pct,
        failed_batches_count=failed_batches_count,
        total_batches_count=total_batches,
        settings=settings,
    )
    skills_conf = compute_demand_confidence(
        supporting_postings=analyzed_relevant_count,
        analyzed_postings=analyzed_relevant_count,
        failed_batches_count=failed_batches_count,
        total_batches_count=total_batches,
        settings=settings,
    )

    stats = MarketStatistics(
        demand=demand,
        compensation=compensation,
        top_skills=top_skills,
        demand_confidence=demand_conf,
        compensation_confidence=comp_conf,
        skills_confidence=skills_conf,
        failed_batches_count=failed_batches_count,
        total_batches_count=total_batches,
    )
    return stats, failed_notes, final_relevant_postings
