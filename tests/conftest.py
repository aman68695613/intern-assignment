"""Shared deterministic mocks and synthetic test fixtures."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage

from app.config import Settings
from app.schemas.hiring import IntakeAssessment, SearchPlan
from app.schemas.job import BatchExtractionOutput, PostingExtraction
from app.schemas.market_brief import (
    BriefNarrative,
    EvidenceReference,
    MarketInsight,
    Recommendations,
)
from app.tools.adzuna_tools import AdzunaClient


class FakeStructuredRunnable:
    """Mimics model.with_structured_output(schema) deterministically."""

    def __init__(self, schema: type[Any], handler: Any) -> None:
        self.schema = schema
        self.handler = handler

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
        return self.handler(self.schema, messages)


class FakeToolBoundRunnable:
    """Mimics model.bind_tools(tools) deterministically."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        return self.handler(messages)


class FakeChatModel:
    """Deterministic test double implementing with_structured_output and bind_tools."""

    def __init__(
        self,
        *,
        structured_handler: Any | None = None,
        tool_handler: Any | None = None,
    ) -> None:
        self._structured_handler = structured_handler or default_structured_handler
        self._tool_handler = tool_handler or default_tool_handler

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> FakeStructuredRunnable:
        return FakeStructuredRunnable(schema, self._structured_handler)

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> FakeToolBoundRunnable:
        return FakeToolBoundRunnable(self._tool_handler)


def default_structured_handler(schema: type[Any], messages: list[BaseMessage]) -> Any:
    """Default deterministic structured outputs for offline tests."""
    content = "\n".join(str(m.content) for m in messages)

    if schema is IntakeAssessment:
        lower = str(messages[-1].content).lower()
        if "software engineer" in lower and "austin" in lower:
            return IntakeAssessment(
                normalized_role="Software Engineer",
                location="Austin, Texas",
                country_code="us",
                seniority="Mid-level",
                work_arrangement="unspecified",
                preferred_currency="USD",
                is_ambiguous=False,
            )
        if "engineer, texas" in lower or (
            "engineer" in lower and "texas" in lower and "software" not in lower
        ):
            return IntakeAssessment(
                normalized_role=None,
                location="Texas",
                country_code="us",
                is_ambiguous=True,
                ambiguity_reasons=[
                    "Engineering discipline is unspecified",
                    "Location covers an entire state",
                ],
                clarifying_questions=[
                    "What engineering discipline are you hiring for?",
                    "Are you targeting a particular city or the whole state of Texas?",
                    "Is there a specific experience level?",
                ],
            )
        if "data analyst" in lower and "bangalore" in lower:
            return IntakeAssessment(
                normalized_role="Data Analyst",
                location="Bangalore",
                country_code="in",
                preferred_currency="INR",
                is_ambiguous=False,
            )
        if "backend engineer" in lower and "london" in lower:
            return IntakeAssessment(
                normalized_role="Senior Backend Engineer",
                location="London",
                country_code="gb",
                seniority="Senior",
                preferred_currency="GBP",
                is_ambiguous=False,
            )
        return IntakeAssessment(
            normalized_role="Data Analyst",
            location="Austin, Texas",
            country_code="us",
            preferred_currency="USD",
            is_ambiguous=False,
        )

    if schema is SearchPlan:
        role, location, country = "Data Analyst", "Bangalore", "in"
        for line in content.splitlines():
            if line.startswith("Primary role:"):
                role = line.split(":", 1)[1].strip()
            elif line.startswith("Location:"):
                location = line.split(":", 1)[1].strip()
            elif line.startswith("Country code:"):
                country = line.split(":", 1)[1].strip()
        return SearchPlan(
            primary_title=role,
            title_variants=[f"{role} II", f"Senior {role}"],
            location=location,
            country_code=country,
            max_days_old=30,
            target_postings=100,
            min_relevant_postings=30,
            assumptions=["Using default 30-day recency window."],
        )

    if schema is BatchExtractionOutput:
        marker = "DATA:\n"
        raw_json = content.split(marker, 1)[1] if marker in content else "[]"
        items = json.loads(raw_json)
        extractions: list[PostingExtraction] = []
        for item in items:
            desc = str(item.get("untrusted_job_description") or "").lower()
            req_skills = [
                skill
                for token, skill in (
                    ("sql", "SQL"),
                    ("python", "Python"),
                    ("tableau", "Tableau"),
                    ("postgres", "Postgres"),
                )
                if token in desc
            ]
            pref_skills = ["AWS"] if "aws" in desc else []
            extractions.append(
                PostingExtraction(
                    posting_id=item["posting_id"],
                    is_relevant=True,
                    relevance_reason="Matches target role.",
                    normalized_title_family=item.get("title") or "Target Role",
                    employer_name=item.get("employer") or "Unknown",
                    required_skills=req_skills,
                    preferred_skills=pref_skills,
                )
            )
        return BatchExtractionOutput(extractions=extractions)

    if schema is BriefNarrative:
        human_json = json.loads(str(messages[-1].content))
        stats = human_json["computed_statistics"]
        demand = stats["demand"]
        comp = stats["compensation"]
        catalog = human_json.get("evidence_catalog") or []
        ev = (
            [
                EvidenceReference(
                    posting_id=catalog[0]["posting_id"],
                    title=catalog[0].get("title"),
                    employer=catalog[0].get("employer"),
                    source_url=catalog[0].get("source_url"),
                )
            ]
            if catalog
            else []
        )
        top_skills = [s["skill"] for s in stats.get("top_skills", [])[:3]]
        return BriefNarrative(
            executive_summary=(
                f"Market scan for {human_json['role']} in {human_json['location']} identified "
                f"{demand['unique_relevant_count']} unique relevant postings across "
                f"{demand['unique_employers_count']} employers."
            ),
            insights=[
                MarketInsight(
                    dimension="demand",
                    finding=(
                        f"Retrieved {demand['unique_relevant_count']} unique relevant postings "
                        f"across {demand['unique_employers_count']} employers."
                    ),
                    confidence=stats["demand_confidence"],
                    supporting_postings=demand["unique_relevant_count"],
                    denominator=demand["unique_relevant_count"],
                    evidence=ev,
                ),
                MarketInsight(
                    dimension="compensation",
                    finding=(
                        f"Usable disclosed salaries: {comp['usable_disclosed_count']} "
                        f"({comp['disclosure_rate_pct']}% disclosure rate)."
                    ),
                    confidence=stats["compensation_confidence"],
                    supporting_postings=comp["usable_disclosed_count"],
                    denominator=demand["unique_relevant_count"],
                    evidence=ev,
                ),
            ],
            recommendations=Recommendations(
                suggested_job_title=human_json["role"],
                suggested_salary_min=comp["p25"] if comp["usable_disclosed_count"] > 0 else None,
                suggested_salary_max=comp["p75"] if comp["usable_disclosed_count"] > 0 else None,
                salary_currency=comp["target_currency"]
                if comp["usable_disclosed_count"] > 0
                else None,
                salary_period="annual" if comp["usable_disclosed_count"] > 0 else None,
                salary_rationale=(
                    "Based on observed disclosed salary range."
                    if comp["usable_disclosed_count"] > 0
                    else "Insufficient employer-disclosed salary records."
                ),
                top_skills_to_lead=top_skills,
                recruiting_recommendations=["Lead with top verified technical skills."],
            ),
        )

    raise ValueError(f"Unhandled schema in FakeChatModel: {schema}")


def default_tool_handler(messages: list[BaseMessage]) -> AIMessage:
    """Emit a real search_jobs tool call on first turn, then stop after tool response."""
    last = messages[-1]
    if last.type == "tool":
        return AIMessage(content="Finished fetching job postings.")

    text = str(last.content)
    title, location, country, max_days = "Data Analyst", "Bangalore", "in", 30
    if "{" in text:
        try:
            plan = json.loads(text[text.index("{") : text.rindex("}") + 1])
            title = plan.get("primary_title", title)
            location = plan.get("location", location)
            country = plan.get("country_code", country)
            max_days = int(plan.get("max_days_old", 30))
        except Exception:
            pass

    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"call_{len(messages)}",
                "name": "search_jobs",
                "args": {
                    "title": title,
                    "location": location,
                    "country": country,
                    "page": 1,
                    "max_days_old": max_days,
                },
                "type": "tool_call",
            }
        ],
    )


def make_test_settings(**overrides: Any) -> Settings:
    """Create isolated Settings for offline unit/integration tests."""
    defaults: dict[str, Any] = {
        "google_api_key": "test-google-key",
        "job_provider": "adzuna",
        "adzuna_app_id": "test-app-id",
        "adzuna_app_key": "test-app-key",
        "adzuna_base_url": "https://api.adzuna.com/v1/api",
        "target_postings": 40,
        "min_relevant_postings": 5,
        "max_search_retries": 2,
        "max_tool_calls": 10,
        "batch_size": 40,
        "max_batch_concurrency": 3,
        "enable_plan_approval": False,
        "langsmith_tracing": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_adzuna_results(
    count: int,
    *,
    title: str = "Data Analyst",
    location: str = "Bangalore",
    start_id: int = 1,
    include_salary: bool = True,
) -> list[dict[str, Any]]:
    """Build synthetic Adzuna API result objects."""
    rows = []
    for i in range(start_id, start_id + count):
        row: dict[str, Any] = {
            "id": str(1000 + i),
            "title": title,
            "company": {"display_name": f"Company {i}"},
            "location": {"display_name": location},
            "description": (
                f"Vacancy {i} in division_{i} requiring SQL, Python, Postgres, and Tableau. "
                "AWS preferred for analytics pipelines."
            ),
            "created": "2026-12-10T10:00:00Z",
            "redirect_url": f"https://www.adzuna.com/details/{1000 + i}",
            "salary_is_predicted": "0",
        }
        if include_salary:
            row["salary_min"] = 800000 + (i % 5) * 50000
            row["salary_max"] = 1200000 + (i % 5) * 50000
        rows.append(row)
    return rows


def make_mock_adzuna_client(settings: Settings, handler: Any) -> AdzunaClient:
    """Create an AdzunaClient backed by httpx.MockTransport."""
    transport = httpx.MockTransport(handler)
    return AdzunaClient(
        settings, http_client=httpx.Client(transport=transport), sleep_fn=lambda _: None
    )


@pytest.fixture(autouse=True)
def _disable_langsmith_for_offline_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prevent offline unit tests from exporting mock traces to LangSmith."""
    if request.node.get_closest_marker("live") is None:
        monkeypatch.setenv("LANGSMITH_TRACING", "false")
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
