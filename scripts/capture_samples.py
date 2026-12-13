"""Capture genuine live sample runs into samples/clear_request and samples/ambiguous_request."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.schemas.market_brief import RunStateView
from app.services.report_service import render_brief_json, render_brief_markdown
from app.services.scout_service import ScoutService


def _write_sample_bundle(
    out_dir: Path, view: RunStateView, request_payload: dict[str, Any]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if view.final_brief is None:
        raise RuntimeError(
            f"Run {view.thread_id} did not finish with a brief (status={view.status})."
        )

    brief = view.final_brief
    (out_dir / "request.json").write_text(json.dumps(request_payload, indent=2), encoding="utf-8")
    (out_dir / "questions_and_answers.json").write_text(
        json.dumps([c.model_dump(mode="json") for c in brief.run_notes.clarifications], indent=2),
        encoding="utf-8",
    )
    (out_dir / "search_plan.json").write_text(
        json.dumps(
            brief.run_notes.search_plan.model_dump(mode="json")
            if brief.run_notes.search_plan
            else None,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "thread_id": view.thread_id,
                "status": view.status,
                "data_source": brief.run_notes.data_source,
                "collection_timestamp": brief.run_notes.collection_timestamp,
                "search_attempts": [
                    a.model_dump(mode="json") for a in brief.run_notes.search_attempts
                ],
                "raw_postings_count": brief.run_notes.raw_postings_count,
                "duplicate_postings_count": brief.run_notes.duplicate_postings_count,
                "excluded_postings_count": brief.run_notes.excluded_postings_count,
                "unique_relevant_postings_count": brief.run_notes.unique_relevant_postings_count,
                "analyzed_postings_count": brief.run_notes.analyzed_postings_count,
                "warnings": view.warnings,
                "errors": view.errors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "brief.json").write_text(render_brief_json(brief), encoding="utf-8")
    (out_dir / "brief.md").write_text(render_brief_markdown(brief), encoding="utf-8")

    evidence_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for insight in brief.insights:
        for ref in insight.evidence:
            if ref.posting_id not in seen_ids:
                seen_ids.add(ref.posting_id)
                evidence_items.append(
                    {
                        "posting_id": ref.posting_id,
                        "title": ref.title,
                        "employer": ref.employer,
                        "source_url": ref.source_url,
                    }
                )
    (out_dir / "evidence.json").write_text(json.dumps(evidence_items, indent=2), encoding="utf-8")


def main() -> int:
    settings = get_settings()
    if not settings.google_api_key or not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise SystemExit(
            "GOOGLE_API_KEY, ADZUNA_APP_ID, and ADZUNA_APP_KEY must be set in .env before capturing live samples."
        )

    svc = ScoutService(settings=settings)
    base = Path("samples")

    req1 = {"request": "Data Analyst, Bangalore"}
    view1 = svc.start_run(raw_request=req1["request"])
    _write_sample_bundle(base / "clear_request", view1, req1)

    req2 = {
        "request": "Engineer, Texas",
        "documented_answers": ["Software Engineer.", "Austin, Texas.", "Mid-level."],
    }
    paused = svc.start_run(raw_request=req2["request"])
    if paused.status != "awaiting_clarification":
        raise RuntimeError(f"Expected awaiting_clarification, got {paused.status}")
    view2 = svc.resume_run(paused.thread_id, {"answers": req2["documented_answers"]})
    _write_sample_bundle(base / "ambiguous_request", view2, req2)
    if settings.langsmith_tracing:
        from langsmith import Client

        Client().flush()
    print("Captured live sample runs to samples/clear_request and samples/ambiguous_request.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
