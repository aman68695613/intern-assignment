"""Opt-in live smoke test verifying real Gemini + Adzuna integration."""

from __future__ import annotations

import pytest

from app.agents.nodes import GraphDeps
from app.config import Settings
from app.services.report_service import render_brief_json, render_brief_markdown
from app.services.scout_service import ScoutService


@pytest.mark.live
def test_live_smoke_hitl_and_real_adzuna() -> None:
    settings = Settings(
        target_postings=20,
        min_relevant_postings=5,
        max_search_retries=1,
        max_tool_calls=4,
    )
    if not settings.google_api_key or not settings.adzuna_app_id or not settings.adzuna_app_key:
        pytest.skip("Live API credentials not configured.")

    svc = ScoutService(deps=GraphDeps(settings=settings))

    paused = svc.start_run(raw_request="Engineer, Texas")
    assert paused.status == "awaiting_clarification"

    resumed = svc.resume_run(
        paused.thread_id,
        {"answers": ["Software Engineer", "Austin, Texas", "Mid-level"]},
    )
    assert resumed.status in ("completed", "completed_with_warnings")
    assert resumed.final_brief is not None
    assert resumed.final_brief.statistics.demand.raw_fetched_count > 0
    assert render_brief_json(resumed.final_brief)
    assert render_brief_markdown(resumed.final_brief)
