"""Typed LangGraph state definition and reducers for TalentScout AI."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_batches(
    existing: list[dict[str, Any]] | None,
    updates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge parallel BatchAnalysis records deterministically by batch_id."""
    merged: dict[str, dict[str, Any]] = {}
    for item in existing or []:
        if batch_id := item.get("batch_id"):
            merged[batch_id] = item
    for item in updates or []:
        if batch_id := item.get("batch_id"):
            merged[batch_id] = item
    return list(merged.values())


def merge_postings(
    existing: list[dict[str, Any]] | None,
    updates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge JobPosting dicts by posting_id to preserve idempotency across retries."""
    merged: dict[str, dict[str, Any]] = {}
    for item in existing or []:
        if pid := item.get("posting_id"):
            merged[pid] = item
    for item in updates or []:
        if (pid := item.get("posting_id")) and pid not in merged:
            merged[pid] = item
    return list(merged.values())


class ScoutState(TypedDict, total=False):
    """Explicit graph state for the TalentScout workflow (excludes credentials/settings)."""

    # Identity & user request context
    thread_id: str
    user_id: str
    raw_request: str
    preferred_location_hint: str | None
    seniority_hint: str | None
    preferred_currency_hint: str | None
    enable_plan_approval: bool

    # Normalized hiring requirements
    normalized_role: str | None
    location: str | None
    country_code: str
    seniority: str | None
    work_arrangement: str
    preferred_currency: str | None

    # Clarification tracking (HITL interrupt #1)
    is_ambiguous: bool
    ambiguity_reasons: list[str]
    pending_questions: list[str]
    clarifications: Annotated[list[dict[str, Any]], operator.add]
    clarification_attempts: int
    needs_input_reason: str | None

    # Search planning & approval (HITL interrupt #2)
    search_plan: dict[str, Any] | None
    search_plan_history: Annotated[list[dict[str, Any]], operator.add]

    # Tool-calling fetch loop & bounded broadening
    messages: Annotated[list[AnyMessage], add_messages]
    tool_call_count: int
    search_attempts: Annotated[list[dict[str, Any]], operator.add]
    search_broadening_count: int
    round_raw_baseline: int  # Raw posting count at start of current search round
    raw_postings: Annotated[list[dict[str, Any]], merge_postings]

    # Deduplicated & filtered postings
    relevant_postings: list[dict[str, Any]]
    dedupe_stats: dict[str, Any]

    # Parallel Send map-reduce batch analysis
    batch_id: str
    batch_postings: list[dict[str, Any]]
    batch_results: Annotated[list[dict[str, Any]], merge_batches]

    # Deterministic aggregation & validated brief
    market_statistics: dict[str, Any] | None
    hiring_outlook: dict[str, Any] | None
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    draft_brief: dict[str, Any] | None
    validation_errors: list[str]
    brief_validation_attempts: int
    final_brief: dict[str, Any] | None

    # Stage & terminal status
    current_stage: str
    status: str
