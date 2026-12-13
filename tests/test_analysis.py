"""Deterministic unit tests for deduplication, compensation normalization, and skills."""

from __future__ import annotations

from app.schemas.job import JobPosting, PostingExtraction
from app.services.market_analysis import deduplicate_and_filter_postings
from app.utils.salary import compute_compensation_stats
from app.utils.skills import aggregate_skills, normalize_skill_name


def _posting(
    pid: str,
    title: str = "Data Analyst",
    employer: str = "Acme Corp",
    location: str = "Bangalore",
    description: str = "Analyze business metrics with SQL and Python.",
) -> JobPosting:
    return JobPosting(
        posting_id=pid,
        title=title,
        employer=employer,
        location=location,
        country="in",
        description=description,
        collected_at="2026-12-12T00:00:00Z",
    )


def _sal_posting(
    pid: str,
    smin: float | None,
    smax: float | None,
    *,
    currency: str = "USD",
    period: str = "annual",
    predicted: bool = False,
    emp_type: str | None = "full_time",
) -> JobPosting:
    return JobPosting(
        posting_id=pid,
        title="Backend Engineer",
        employer="TechCo",
        location="Austin, TX",
        country="us",
        description="Build APIs.",
        salary_min=smin,
        salary_max=smax,
        salary_currency=currency,
        salary_period=period,  # type: ignore[arg-type]
        salary_is_predicted=predicted,
        employment_type=emp_type,
        collected_at="2026-12-12T00:00:00Z",
    )


def test_dedupe_removes_same_provider_id_and_identical_repost() -> None:
    p1 = _posting("adzuna:in:1")
    p1_dup_id = _posting("adzuna:in:1")
    p1_repost = _posting("adzuna:in:2", employer="Acme Corp Inc.")
    p_distinct = _posting(
        "adzuna:in:3",
        description="Lead healthcare clinical claims reporting and hospital KPI dashboards using Tableau and SAS.",
    )

    res = deduplicate_and_filter_postings(
        [p1, p1_dup_id, p1_repost, p_distinct],
        target_role="Data Analyst",
    )
    assert res.raw_count == 4
    assert res.duplicate_count == 2
    assert res.relevant_count == 2
    assert {p.posting_id for p in res.relevant_postings} == {"adzuna:in:1", "adzuna:in:3"}


def test_unrelated_postings_excluded_from_relevant_count() -> None:
    relevant = _posting("adzuna:in:1", title="Senior Data Analyst")
    unrelated = _posting(
        "adzuna:in:2",
        title="Warehouse Forklift Operator",
        description="Operate forklifts and load pallets in distribution warehouse.",
    )
    res = deduplicate_and_filter_postings([relevant, unrelated], target_role="Data Analyst")
    assert res.relevant_count == 1
    assert res.excluded_count == 1


def test_compensation_normalization_excludes_predicted_invalid_and_unconverted_currencies() -> None:
    postings = [
        _sal_posting("1", 100000, 120000, period="annual"),
        _sal_posting("2", 10000, 10000, period="monthly"),
        _sal_posting("3", 50, 50, period="hourly"),
        _sal_posting("4", 50, 50, period="hourly", emp_type="part_time"),
        _sal_posting("5", 150000, 100000, period="annual"),
        _sal_posting("6", None, None),
        _sal_posting("7", 130000, 130000, predicted=True),
        _sal_posting("8", 80000, 80000, currency="GBP", period="annual"),
    ]
    stats = compute_compensation_stats(postings, target_currency="USD")

    assert stats.usable_disclosed_count == 3
    assert stats.disclosed_count == 6
    assert stats.predicted_excluded_count == 1
    assert stats.predicted_median == 130000.0
    assert stats.excluded_incompatible_count == 3
    assert stats.median == 110000.0
    assert stats.p25 == 107000.0
    assert stats.p75 == 115000.0


def test_explicit_fx_rate_converts_currency_with_provenance() -> None:
    postings = [
        _sal_posting("1", 100000, 100000, currency="USD", period="annual"),
        _sal_posting("2", 100000, 100000, currency="GBP", period="annual"),
    ]
    stats = compute_compensation_stats(
        postings,
        target_currency="USD",
        fx_rates={"GBP_USD": 1.25},
        fx_rates_as_of="2026-12-12",
    )
    assert stats.usable_disclosed_count == 2
    assert stats.median == 112500.0
    assert stats.fx_provenance is not None
    assert "2026-12-12" in stats.fx_provenance


def test_skill_aliases_and_distinct_languages() -> None:
    assert normalize_skill_name("Postgres") == "PostgreSQL"
    assert normalize_skill_name("JS") == "JavaScript"
    assert normalize_skill_name("TS") == "TypeScript"
    assert normalize_skill_name("K8s") == "Kubernetes"
    assert normalize_skill_name("Amazon Web Services") == "AWS"
    assert normalize_skill_name("NodeJS") == "Node.js"
    assert normalize_skill_name("Java") == "Java"
    assert normalize_skill_name("JavaScript") == "JavaScript"
    assert normalize_skill_name("Java") != normalize_skill_name("JavaScript")
    assert normalize_skill_name("GenAI") == "Generative AI"
    assert normalize_skill_name("Generative AI") == "Generative AI"
    assert normalize_skill_name("ML") == "Machine Learning"
    assert normalize_skill_name("Natural Language Processing") == "NLP"


def test_repeated_skill_and_duplicate_posting_do_not_inflate_counts() -> None:
    ext1 = PostingExtraction(
        posting_id="p1",
        is_relevant=True,
        relevance_reason="Match",
        normalized_title_family="Backend Engineer",
        employer_name="Co",
        required_skills=["Postgres", "PostgreSQL", "JS", "Java"],
        preferred_skills=["PostgreSQL", "JavaScript"],
    )
    ext1_dup = ext1.model_copy()
    ext2 = PostingExtraction(
        posting_id="p2",
        is_relevant=True,
        relevance_reason="Match",
        normalized_title_family="Backend Engineer",
        employer_name="Co2",
        required_skills=["K8s", "Java"],
    )

    stats = aggregate_skills([ext1, ext1_dup, ext2], analyzed_relevant_count=2)
    by_name = {s.skill: s for s in stats}

    assert by_name["PostgreSQL"].posting_count == 1
    assert by_name["PostgreSQL"].required_count == 1
    assert by_name["PostgreSQL"].preferred_count == 0
    assert by_name["Java"].posting_count == 2
    assert by_name["JavaScript"].posting_count == 1
    assert by_name["Kubernetes"].posting_count == 1
