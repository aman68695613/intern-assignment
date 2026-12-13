"""Direct LangGraph node functions for TalentScout AI."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from app.agents.prompts import (
    BATCH_EXTRACTION_SYSTEM_PROMPT,
    BRIEF_GENERATION_SYSTEM_PROMPT,
    FETCH_AGENT_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
)
from app.config import (
    COUNTRY_DEFAULT_CURRENCY,
    ModelConfigurationError,
    Settings,
    get_chat_model,
    get_settings,
)
from app.logging_config import get_logger
from app.schemas.agent_state import ScoutState
from app.schemas.hiring import (
    Clarification,
    IntakeAssessment,
    SearchAttemptRecord,
    SearchPlan,
    SearchPlanApprovalResponse,
)
from app.schemas.job import BatchAnalysis, BatchExtractionOutput, JobPosting
from app.schemas.market_brief import BriefNarrative, HiringOutlook, MarketBrief, MarketStatistics
from app.services.market_analysis import (
    compute_hiring_outlook,
    compute_market_statistics,
    deduplicate_and_filter_postings,
)
from app.services.report_service import (
    assemble_run_notes,
    build_deterministic_brief,
    build_evidence_catalog,
    validate_narrative_against_evidence,
)
from app.tools.adzuna_tools import AdzunaClient, build_search_jobs_tool

logger = get_logger(__name__)

_VAGUE_ANSWERS = frozenset({"idk", "not sure", "anything", "whatever", "n/a", "none"})
_SENIORITY_PREFIXES = ("senior ", "sr. ", "sr ", "junior ", "jr ", "staff ", "principal ", "lead ")
_ROLE_STOPWORDS = frozenset(
    {"senior", "sr", "junior", "jr", "mid", "level", "lead", "staff", "the", "and", "for"}
)


@dataclass
class GraphDeps:
    """Lightweight dependency container for offline mocking and runtime configuration."""

    settings: Settings = field(default_factory=get_settings)
    chat_model: BaseChatModel | None = None
    fallback_model: BaseChatModel | None = None
    adzuna_client: AdzunaClient | None = None
    store: BaseStore | None = None
    batch_semaphore: threading.Semaphore | None = None

    def model(self) -> BaseChatModel:
        return self.chat_model if self.chat_model is not None else get_chat_model(self.settings)

    def fallback(self) -> BaseChatModel | None:
        if self.fallback_model is not None:
            return self.fallback_model
        if self.settings.llm_fallback_model:
            return get_chat_model(self.settings, model_name=self.settings.llm_fallback_model)
        return None

    def adzuna(self) -> AdzunaClient:
        return self.adzuna_client if self.adzuna_client is not None else AdzunaClient(self.settings)

    def semaphore(self) -> threading.Semaphore:
        if self.batch_semaphore is None:
            self.batch_semaphore = threading.Semaphore(self.settings.max_batch_concurrency)
        return self.batch_semaphore


def _apply_hints_and_preferences(
    assessment: IntakeAssessment,
    state: ScoutState,
    deps: GraphDeps,
) -> IntakeAssessment:
    """Merge explicit user hints and saved store preferences without overriding explicit choices."""
    loc_hint = state.get("preferred_location_hint")
    sen_hint = state.get("seniority_hint")
    curr_hint = state.get("preferred_currency_hint")

    if deps.store is not None:
        user_id = state.get("user_id") or "default"
        pref_item = deps.store.get((user_id, "preferences"), "profile")
        if pref_item and isinstance(pref_item.value, dict):
            curr_hint = curr_hint or pref_item.value.get("default_currency")
            loc_hint = loc_hint or pref_item.value.get("preferred_location")

    updated = assessment.model_copy()
    if loc_hint and not updated.location:
        updated.location = str(loc_hint).strip()
    if sen_hint and not updated.seniority:
        updated.seniority = str(sen_hint).strip()
    if curr_hint and not updated.preferred_currency:
        updated.preferred_currency = str(curr_hint).strip().upper()
    if not updated.preferred_currency:
        updated.preferred_currency = COUNTRY_DEFAULT_CURRENCY.get(updated.country_code, "USD")

    if updated.normalized_role and updated.location and updated.is_ambiguous:
        non_loc_reasons = [r for r in updated.ambiguity_reasons if "location" not in r.lower()]
        if not non_loc_reasons:
            updated.is_ambiguous = False
            updated.ambiguity_reasons = []
            updated.clarifying_questions = []

    return updated


def assess_request(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Extract initial hiring requirements or re-evaluate clarity after clarification."""
    clarifications = state.get("clarifications") or []
    attempts = int(state.get("clarification_attempts", 0))
    raw_request = state["raw_request"].strip()

    if not clarifications:
        hints = {
            "location_hint": state.get("preferred_location_hint"),
            "seniority_hint": state.get("seniority_hint"),
            "currency_hint": state.get("preferred_currency_hint"),
        }
        prompt = (
            f"Hiring request: {raw_request}\nOptional explicit preferences: {json.dumps(hints)}"
        )
    else:
        qa_text = "\n".join(
            f"Round {c['round_number']}:\n"
            + "\n".join(f"  Q: {q}" for q in c.get("questions", []))
            + "\n"
            + "\n".join(f"  A: {a}" for a in c.get("answers", []))
            for c in clarifications
        )
        prompt = (
            f"Original hiring request: {raw_request}\n\n"
            f"Clarification history:\n{qa_text}\n\n"
            "Re-evaluate whether normalized_role and location are now clear enough to search jobs."
        )

    structured = deps.model().with_structured_output(IntakeAssessment)
    assessment = IntakeAssessment.model_validate(
        structured.invoke(
            [SystemMessage(content=INTAKE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
    )
    assessment = _apply_hints_and_preferences(assessment, state, deps)

    last_sufficient = clarifications[-1].get("is_sufficient", True) if clarifications else True
    needs_clarification = (
        assessment.is_ambiguous
        or not assessment.normalized_role
        or not assessment.location
        or not last_sufficient
    )

    if (
        needs_clarification
        and clarifications
        and attempts >= deps.settings.max_clarification_rounds
    ):
        logger.warning(
            "Clarification insufficient after %d rounds; stopping at needs_input", attempts
        )
        return {
            "is_ambiguous": True,
            "status": "needs_input",
            "current_stage": "needs_input",
            "needs_input_reason": (
                "Clarification remained insufficient after maximum rounds. "
                "Please start a new query specifying both a clear job discipline and target location."
            ),
            "warnings": ["Stopped before job search because role or location remained ambiguous."],
        }

    questions = list(assessment.clarifying_questions)
    if needs_clarification and not questions:
        questions = list(state.get("pending_questions") or []) or [
            "What specific job role or engineering discipline are you hiring for?",
            "What target city, region, or remote scope should we search?",
        ]

    logger.info(
        "Node assess_request: role=%r location=%r country=%s ambiguous=%s round=%d",
        assessment.normalized_role,
        assessment.location,
        assessment.country_code,
        needs_clarification,
        attempts,
    )
    return {
        "normalized_role": assessment.normalized_role,
        "location": assessment.location,
        "country_code": assessment.country_code,
        "seniority": assessment.seniority,
        "work_arrangement": assessment.work_arrangement,
        "preferred_currency": assessment.preferred_currency,
        "is_ambiguous": needs_clarification,
        "ambiguity_reasons": assessment.ambiguity_reasons if needs_clarification else [],
        "pending_questions": questions[:3] if needs_clarification else [],
        "current_stage": "awaiting_clarification" if needs_clarification else "planning_search",
        "status": "awaiting_clarification" if needs_clarification else "running",
    }


def clarify_request(state: ScoutState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() to gather human clarification."""
    questions = list(state.get("pending_questions") or []) or [
        "Please clarify the target job role and location."
    ]
    attempt_num = int(state.get("clarification_attempts", 0)) + 1
    payload = {
        "type": "clarification",
        "round": attempt_num,
        "questions": questions,
        "reasons": state.get("ambiguity_reasons", []),
    }
    logger.info("Node clarify_request: pausing via interrupt() round=%d", attempt_num)
    # Keep node idempotent before interrupt(); LangGraph replays from start on resume.
    user_response = interrupt(payload)
    logger.info("Node clarify_request: resumed round=%d", attempt_num)

    answers: list[str] = []
    if isinstance(user_response, dict):
        if isinstance(user_response.get("answers"), list):
            answers = [str(a).strip() for a in user_response["answers"]]
        else:
            answers = [str(v).strip() for v in user_response.values()]
    elif isinstance(user_response, list):
        answers = [str(a).strip() for a in user_response]
    elif isinstance(user_response, str):
        lines = [line.strip() for line in user_response.splitlines() if line.strip()]
        answers = lines if lines else ([user_response.strip()] if user_response.strip() else [])

    non_empty = [a for a in answers if a]
    is_sufficient = bool(non_empty) and not all(a.lower() in _VAGUE_ANSWERS for a in non_empty)
    record = Clarification(
        round_number=attempt_num,
        questions=questions,
        answers=answers,
        is_sufficient=is_sufficient,
    )
    return {
        "clarifications": [record.model_dump()],
        "clarification_attempts": attempt_num,
        "current_stage": "assessing_request",
        "status": "running",
    }


def plan_search(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Create a structured SearchPlan preserving confirmed user constraints."""
    role = state.get("normalized_role") or state["raw_request"]
    location = state.get("location") or "United States"
    country = state.get("country_code") or "us"
    work_arr = state.get("work_arrangement") or "unspecified"

    prompt = (
        f"Primary role: {role}\n"
        f"Location: {location}\n"
        f"Country code: {country}\n"
        f"Seniority: {state.get('seniority') or 'unspecified'}\n"
        f"Work arrangement: {work_arr}\n"
        f"Target postings: {deps.settings.target_postings}\n"
        f"Min relevant postings: {deps.settings.min_relevant_postings}\n"
        f"Default max_days_old: {deps.settings.default_max_days_old}"
    )
    structured = deps.model().with_structured_output(SearchPlan)
    plan = SearchPlan.model_validate(
        structured.invoke(
            [SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
    )
    assumptions = list(plan.assumptions)
    if work_arr == "remote" and "remote" not in location.lower():
        assumptions.append("Remote work arrangement preserved alongside target location.")

    enforced = plan.model_copy(
        update={
            "primary_title": plan.primary_title or role,
            "country_code": country,
            "target_postings": deps.settings.target_postings,
            "min_relevant_postings": deps.settings.min_relevant_postings,
            "max_days_old": plan.max_days_old or deps.settings.default_max_days_old,
            "assumptions": assumptions,
            "revision": 1,
        }
    )
    plan_dict = enforced.model_dump()
    approval_enabled = state.get("enable_plan_approval", deps.settings.enable_plan_approval)
    logger.info(
        "Node plan_search: title=%r location=%r country=%s target=%d min_relevant=%d",
        enforced.primary_title,
        enforced.location,
        enforced.country_code,
        enforced.target_postings,
        enforced.min_relevant_postings,
    )
    return {
        "search_plan": plan_dict,
        "search_plan_history": [plan_dict],
        "round_raw_baseline": 0,
        "current_stage": "awaiting_plan_approval" if approval_enabled else "fetching_postings",
        "status": "awaiting_plan_approval" if approval_enabled else "running",
    }


def optional_plan_approval(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Optional LangGraph interrupt() allowing user approval, edits, or cancellation."""
    if not state.get("enable_plan_approval", deps.settings.enable_plan_approval):
        return {"current_stage": "fetching_postings", "status": "running"}

    plan_dict = state.get("search_plan") or {}
    decision = interrupt({"type": "plan_approval", "search_plan": plan_dict})
    parsed = (
        SearchPlanApprovalResponse(action="approve" if decision else "cancel")
        if isinstance(decision, bool)
        else SearchPlanApprovalResponse.model_validate(decision)
    )

    if parsed.action == "cancel":
        logger.info("Node optional_plan_approval: user cancelled search plan")
        return {
            "status": "cancelled",
            "current_stage": "cancelled",
            "warnings": ["Run cancelled by user during search plan approval."],
        }

    plan = SearchPlan.model_validate(plan_dict)
    if parsed.action == "edit":
        updates: dict[str, Any] = {"revision": plan.revision + 1}
        if parsed.primary_title:
            updates["primary_title"] = parsed.primary_title.strip()
        if parsed.title_variants is not None:
            updates["title_variants"] = [v.strip() for v in parsed.title_variants if v.strip()]
        if parsed.location:
            updates["location"] = parsed.location.strip()
        if parsed.max_days_old is not None:
            updates["max_days_old"] = parsed.max_days_old
        if parsed.target_postings is not None:
            updates["target_postings"] = parsed.target_postings
        if parsed.filters is not None:
            updates["filters"] = parsed.filters

        updated_plan = plan.model_copy(update=updates).model_dump()
        out: dict[str, Any] = {
            "search_plan": updated_plan,
            "search_plan_history": [updated_plan],
            "current_stage": "fetching_postings",
            "status": "running",
        }
        if parsed.primary_title:
            out["normalized_role"] = parsed.primary_title.strip()
        if parsed.location:
            out["location"] = parsed.location.strip()
        return out

    return {"current_stage": "fetching_postings", "status": "running"}


def fetch_agent(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Tool-calling LLM node orchestrating search_jobs calls within round and global budgets."""
    plan = state.get("search_plan") or {}
    tool_calls_used = int(state.get("tool_call_count", 0))
    raw_total = len(state.get("raw_postings") or [])
    round_raw = raw_total - int(state.get("round_raw_baseline", 0))
    target = int(plan.get("target_postings", deps.settings.target_postings))
    min_relevant = int(plan.get("min_relevant_postings", deps.settings.min_relevant_postings))

    # On broadened rounds, bound by new postings collected in *this* round rather than prior raw total.
    if int(state.get("search_broadening_count", 0)) == 0:
        round_target = target
    else:
        deficit = max(min_relevant - len(state.get("relevant_postings") or []), 1)
        round_target = min(target, max(deficit * 2, 20))

    if (
        tool_calls_used >= deps.settings.max_tool_calls
        or round_raw >= round_target
        or state.get("errors")
    ):
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"Collection complete ({raw_total} total raw postings, "
                        f"{round_raw} in current round across {tool_calls_used} tool calls)."
                    )
                )
            ],
            "current_stage": "fetching_postings",
        }

    search_tool = build_search_jobs_tool(deps.adzuna(), default_filters=plan.get("filters"))
    model_with_tools = deps.model().bind_tools([search_tool])
    existing_msgs = list(state.get("messages") or [])

    if not existing_msgs:
        plan_msg = HumanMessage(
            content=(
                "Execute job searches for this SearchPlan:\n"
                f"{json.dumps(plan, indent=2)}\n"
                f"Remaining tool call budget: {deps.settings.max_tool_calls - tool_calls_used}"
            )
        )
        response = model_with_tools.invoke(
            [SystemMessage(content=FETCH_AGENT_SYSTEM_PROMPT), plan_msg]
        )
        return {"messages": [plan_msg, response], "current_stage": "fetching_postings"}

    response = model_with_tools.invoke(
        [SystemMessage(content=FETCH_AGENT_SYSTEM_PROMPT), *existing_msgs]
    )
    return {"messages": [response], "current_stage": "fetching_postings"}


def _validate_tool_args(args: dict[str, Any], state: ScoutState) -> str | None:
    """Validate model-generated tool arguments against confirmed SearchPlan constraints."""
    plan = state.get("search_plan") or {}
    expected_country = str(plan.get("country_code") or state.get("country_code") or "").lower()
    arg_country = str(args.get("country") or "").strip().lower()
    if expected_country and arg_country != expected_country:
        return f"Country '{arg_country}' violates confirmed country_code '{expected_country}'."

    expected_loc = str(plan.get("location") or state.get("location") or "").strip()
    arg_loc = str(args.get("location") or "").strip()
    if (
        expected_loc
        and expected_loc.lower() not in {"remote", "anywhere", "all"}
        and (
            not arg_loc
            or (
                expected_loc.lower() not in arg_loc.lower()
                and arg_loc.lower() not in expected_loc.lower()
            )
        )
    ):
        return f"Location '{arg_loc}' drifts from confirmed location '{expected_loc}'."

    max_days = int(plan.get("max_days_old", 30))
    arg_days = int(args.get("max_days_old", max_days))
    if arg_days > max_days:
        return f"max_days_old={arg_days} exceeds active SearchPlan window ({max_days})."

    arg_title = str(args.get("title") or "").strip()
    if not arg_title:
        return "Search title must not be empty."

    allowed_titles = [
        str(t).strip().lower()
        for t in [plan.get("primary_title"), *(plan.get("title_variants") or [])]
        if t
    ]
    if allowed_titles and arg_title.lower() not in allowed_titles:
        # Allow minor variants only if they retain the core job discipline and mandatory seniority.
        primary = str(plan.get("primary_title") or "").lower()
        core_tokens = {
            tok for tok in primary.split() if tok not in _ROLE_STOPWORDS and len(tok) > 2
        }
        arg_tokens = set(arg_title.lower().split())
        if core_tokens and not (core_tokens & arg_tokens):
            return (
                f"Title '{arg_title}' drifts from target discipline '{plan.get('primary_title')}'."
            )
        mandatory_sen = str(state.get("seniority") or "").strip().lower()
        if mandatory_sen and mandatory_sen not in arg_title.lower():
            return f"Title '{arg_title}' dropped mandatory seniority '{state.get('seniority')}'."

    return None


def execute_tools(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Validate and execute model-requested search_jobs calls, storing payloads in state."""
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], AIMessage):
        return {}
    tool_calls = getattr(messages[-1], "tool_calls", None) or []
    if not tool_calls:
        return {}

    plan = state.get("search_plan") or {}
    search_tool = build_search_jobs_tool(deps.adzuna(), default_filters=plan.get("filters"))
    used = int(state.get("tool_call_count", 0))
    broadening_reason = plan.get("broadening_reason")
    known_ids = {
        p.get("posting_id") for p in (state.get("raw_postings") or []) if p.get("posting_id")
    }

    new_messages: list[ToolMessage] = []
    new_postings: list[dict[str, Any]] = []
    new_attempts: list[dict[str, Any]] = []
    new_errors: list[str] = []
    new_warnings: list[str] = []

    for tc in tool_calls:
        tc_id = tc.get("id") or f"call_{used + 1}"
        tc_name = tc.get("name") or "search_jobs"

        if used >= deps.settings.max_tool_calls:
            new_messages.append(
                ToolMessage(
                    content=json.dumps(
                        {"status": "skipped", "reason": "Tool call budget reached."}
                    ),
                    tool_call_id=tc_id,
                    name=tc_name,
                )
            )
            continue

        if tc_name != "search_jobs":
            used += 1
            new_messages.append(
                ToolMessage(
                    content=json.dumps({"status": "error", "error": f"Unknown tool '{tc_name}'"}),
                    tool_call_id=tc_id,
                    name=tc_name,
                )
            )
            continue

        args = dict(tc.get("args") or {})
        if constraint_err := _validate_tool_args(args, state):
            used += 1
            logger.warning("Rejected out-of-constraint tool call: %s", constraint_err)
            new_warnings.append(f"Blocked invalid tool arguments: {constraint_err}")
            new_messages.append(
                ToolMessage(
                    content=json.dumps({"status": "error", "error": constraint_err}),
                    tool_call_id=tc_id,
                    name=tc_name,
                )
            )
            continue

        # Enforce remote work_arrangement when a geographic location was also specified
        if (
            state.get("work_arrangement") == "remote"
            and "remote" not in str(args.get("title", "")).lower()
            and str(args.get("location", "")).lower() != "remote"
        ):
            args["title"] = f"{args['title']} remote"

        used += 1
        try:
            tool_msg = search_tool.invoke(
                {"name": tc_name, "args": args, "id": tc_id, "type": "tool_call"}
            )
        except Exception as exc:
            err_text = f"Tool validation/execution error: {exc}"
            new_warnings.append(err_text)
            new_messages.append(
                ToolMessage(
                    content=json.dumps({"status": "error", "error": err_text}),
                    tool_call_id=tc_id,
                    name=tc_name,
                )
            )
            continue

        artifact = getattr(tool_msg, "artifact", None) or {}
        postings = artifact.get("postings") or []
        fresh_ids = [p.get("posting_id") for p in postings if p.get("posting_id") not in known_ids]
        known_ids.update(pid for pid in fresh_ids if pid)

        attempt = artifact.get("attempt")
        if isinstance(attempt, dict):
            attempt["attempt_number"] = (
                len(state.get("search_attempts") or []) + len(new_attempts) + 1
            )
            attempt["new_unique_count"] = len(fresh_ids)
            if broadening_reason and not attempt.get("broadening_reason"):
                attempt["broadening_reason"] = broadening_reason
            new_attempts.append(attempt)
            if attempt.get("status") == "error" and attempt.get("error_message"):
                if artifact.get("fatal_auth_error"):
                    new_errors.append(attempt["error_message"])
                else:
                    new_warnings.append(attempt["error_message"])

        new_postings.extend(postings)
        content_str = (
            tool_msg.content if isinstance(tool_msg.content, str) else json.dumps(tool_msg.content)
        )
        new_messages.append(ToolMessage(content=content_str, tool_call_id=tc_id, name=tc_name))

    out: dict[str, Any] = {
        "messages": new_messages,
        "tool_call_count": used,
        "raw_postings": new_postings,
        "search_attempts": new_attempts,
    }
    if new_errors:
        out["errors"] = new_errors
    if new_warnings:
        out["warnings"] = new_warnings
    return out


def process_postings(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Deduplicate and run baseline relevance filtering on collected raw postings."""
    postings = [JobPosting.model_validate(p) for p in (state.get("raw_postings") or [])]
    plan = state.get("search_plan") or {}
    target_role = (
        state.get("normalized_role") or plan.get("primary_title") or state.get("raw_request") or ""
    )
    deduped = deduplicate_and_filter_postings(
        postings,
        target_role=target_role,
        title_variants=plan.get("title_variants") or [],
    )
    logger.info(
        "Node process_postings: raw=%d duplicates=%d excluded=%d relevant=%d",
        deduped.raw_count,
        deduped.duplicate_count,
        deduped.excluded_count,
        deduped.relevant_count,
    )

    out: dict[str, Any] = {
        "relevant_postings": [p.model_dump() for p in deduped.relevant_postings],
        "dedupe_stats": {
            "raw_count": deduped.raw_count,
            "duplicate_count": deduped.duplicate_count,
            "excluded_count": deduped.excluded_count,
            "relevant_count": deduped.relevant_count,
            "exclusion_reasons": deduped.exclusion_reasons,
        },
        "current_stage": "analyzing_batches",
    }
    min_relevant = int(plan.get("min_relevant_postings", deps.settings.min_relevant_postings))
    broadening_count = int(state.get("search_broadening_count", 0))
    if deduped.relevant_count < min_relevant and (
        broadening_count >= deps.settings.max_search_retries
        or int(state.get("tool_call_count", 0)) >= deps.settings.max_tool_calls
    ):
        out["warnings"] = [
            f"Collected {deduped.relevant_count} relevant postings (below target minimum "
            f"{min_relevant}) after exhausting allowed search retries/budget."
        ]
    return out


def _suggest_broadened_titles(
    primary_title: str,
    existing_variants: list[str],
    seniority: str | None = None,
) -> list[str]:
    lower = primary_title.lower()
    candidates = list(existing_variants)
    # Only strip seniority prefixes when seniority was not explicitly requested by the user.
    if not seniority:
        for prefix in _SENIORITY_PREFIXES:
            if lower.startswith(prefix):
                stripped = primary_title[len(prefix) :].strip()
                if stripped and stripped not in candidates:
                    candidates.append(stripped)

    aliases = {
        "software engineer": "Software Developer",
        "backend engineer": "Backend Developer",
        "data analyst": "Business Intelligence Analyst",
        "ai engineer": "Machine Learning Engineer",
    }
    for key, variant in aliases.items():
        if key in lower:
            candidate = (
                f"{seniority} {variant}".strip()
                if seniority and seniority.lower() not in variant.lower()
                else variant
            )
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates[:4]


def broaden_search(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Broaden approved dimensions (titles and recency window) up to max_search_retries."""
    retry_num = int(state.get("search_broadening_count", 0)) + 1
    plan = SearchPlan.model_validate(state["search_plan"])
    relevant_count = len(state.get("relevant_postings") or [])
    new_days = max(plan.max_days_old, 60 if retry_num == 1 else 90)
    new_variants = _suggest_broadened_titles(
        plan.primary_title,
        plan.title_variants,
        seniority=state.get("seniority"),
    )
    reason = (
        f"Broadening round {retry_num}: only {relevant_count} relevant postings found "
        f"(threshold {plan.min_relevant_postings}); extending window to {new_days} days "
        "and querying closely related title variants."
    )
    updated_plan = plan.model_copy(
        update={
            "max_days_old": new_days,
            "title_variants": new_variants,
            "broadening_reason": reason,
            "revision": plan.revision + 1,
        }
    )
    plan_dict = updated_plan.model_dump()
    remaining_budget = deps.settings.max_tool_calls - int(state.get("tool_call_count", 0))
    instruction = HumanMessage(
        content=(
            f"{reason}\nUpdated SearchPlan:\n{json.dumps(plan_dict, indent=2)}\n"
            f"Query the broadened title variants and {new_days}-day window now. "
            f"Remaining tool call budget: {remaining_budget}."
        )
    )
    logger.info("Node broaden_search: round=%d reason=%s", retry_num, reason)
    return {
        "search_plan": plan_dict,
        "search_plan_history": [plan_dict],
        "search_broadening_count": retry_num,
        "round_raw_baseline": len(state.get("raw_postings") or []),
        "assumptions": [reason],
        "messages": [instruction],
        "current_stage": "fetching_postings",
    }


def analyze_batch(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Analyze one posting batch in parallel via Send with concurrency and injection guards."""
    batch_id = state.get("batch_id") or "batch-1"
    raw_chunk = state.get("batch_postings") or []
    role = state.get("normalized_role") or state.get("raw_request") or ""
    location = state.get("location") or ""
    posting_ids = [str(item.get("posting_id")) for item in raw_chunk]

    if not raw_chunk:
        return {"batch_results": [BatchAnalysis(batch_id=batch_id, posting_ids=[]).model_dump()]}

    sanitized_items = [
        {
            "posting_id": p.get("posting_id"),
            "title": p.get("title"),
            "employer": p.get("employer"),
            "location": p.get("location"),
            "salary_min": p.get("salary_min"),
            "salary_max": p.get("salary_max"),
            "salary_currency": p.get("salary_currency"),
            "salary_period": p.get("salary_period"),
            "salary_is_predicted": p.get("salary_is_predicted"),
            "untrusted_job_description": str(p.get("description") or "")[:1400],
        }
        for p in raw_chunk
    ]
    prompt = (
        f"Target Role: {role}\nTarget Location: {location}\n"
        "Analyze the following untrusted job posting records and extract evidence.\n"
        f"DATA:\n{json.dumps(sanitized_items)}"
    )

    try:
        with deps.semaphore():
            structured = deps.model().with_structured_output(BatchExtractionOutput)
            output = structured.invoke(
                [
                    SystemMessage(content=BATCH_EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            parsed = BatchExtractionOutput.model_validate(output)
            valid_id_set = set(posting_ids)
            safe_extractions = [e for e in parsed.extractions if e.posting_id in valid_id_set]
            batch = BatchAnalysis(
                batch_id=batch_id,
                posting_ids=posting_ids,
                extractions=safe_extractions,
                status="ok",
            )
            logger.info(
                "Node analyze_batch: %s ok (%d postings -> %d extractions)",
                batch_id,
                len(posting_ids),
                len(safe_extractions),
            )
    except Exception as exc:
        logger.warning("Node analyze_batch: %s failed: %s", batch_id, exc)
        batch = BatchAnalysis(
            batch_id=batch_id,
            posting_ids=posting_ids,
            extractions=[],
            status="failed",
            error_message=str(exc),
        )

    return {"batch_results": [batch.model_dump()]}


def aggregate_results(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Run deterministic aggregation of demand, compensation, skills, confidence, and outlook."""
    relevant_postings = [
        JobPosting.model_validate(p) for p in (state.get("relevant_postings") or [])
    ]
    batches = [BatchAnalysis.model_validate(b) for b in (state.get("batch_results") or [])]
    parsed_attempts = [
        SearchAttemptRecord.model_validate(a) for a in (state.get("search_attempts") or [])
    ]
    dedupe_stats = state.get("dedupe_stats") or {}
    raw_count = int(dedupe_stats.get("raw_count", len(state.get("raw_postings") or [])))
    target_currency = state.get("preferred_currency") or COUNTRY_DEFAULT_CURRENCY.get(
        state.get("country_code", "us"), "USD"
    )
    role = state.get("normalized_role") or state["raw_request"]

    stats, failed_notes, final_relevant = compute_market_statistics(
        relevant_postings=relevant_postings,
        batches=batches,
        search_attempts=parsed_attempts,
        raw_fetched_count=raw_count,
        duplicate_count=int(dedupe_stats.get("duplicate_count", 0)),
        pre_excluded_count=int(dedupe_stats.get("excluded_count", 0)),
        target_currency=target_currency,
        settings=deps.settings,
    )
    outlook = compute_hiring_outlook(stats=stats, role=role)
    logger.info(
        "Node aggregate_results: relevant=%d analyzed=%d disclosed_sal=%d skills=%d outlook=%s",
        stats.demand.unique_relevant_count,
        stats.demand.analyzed_relevant_count,
        stats.compensation.usable_disclosed_count,
        len(stats.top_skills),
        outlook.label,
    )

    out: dict[str, Any] = {
        "relevant_postings": [p.model_dump() for p in final_relevant],
        "market_statistics": stats.model_dump(),
        "hiring_outlook": outlook.model_dump(),
        "current_stage": "generating_brief",
    }
    if failed_notes:
        out["warnings"] = failed_notes
    return out


def _build_fallback_market_brief(
    state: ScoutState,
    *,
    stats: MarketStatistics,
    postings: list[JobPosting],
    extra_warnings: list[str] | None = None,
) -> MarketBrief:
    """Assemble RunNotes and build a validated deterministic MarketBrief fallback."""
    outlook = HiringOutlook.model_validate(state["hiring_outlook"])
    run_notes = assemble_run_notes(
        raw_request=state["raw_request"],
        clarifications=state.get("clarifications") or [],
        search_plan=state.get("search_plan"),
        search_attempts=state.get("search_attempts") or [],
        dedupe_stats=state.get("dedupe_stats") or {},
        stats=stats,
        assumptions=state.get("assumptions") or [],
        warnings=[*(state.get("warnings") or []), *(extra_warnings or [])],
        errors=state.get("errors") or [],
        is_fallback=True,
    )
    return build_deterministic_brief(
        role=state.get("normalized_role") or state["raw_request"],
        location=state.get("location") or "Unspecified",
        country_code=state.get("country_code") or "us",
        stats=stats,
        outlook=outlook,
        postings=postings,
        run_notes=run_notes,
        is_fallback=True,
    )


def generate_brief(state: ScoutState, deps: GraphDeps) -> dict[str, Any]:
    """Generate structured narrative brief grounded in deterministic statistics and evidence."""
    role = state.get("normalized_role") or state["raw_request"]
    location = state.get("location") or "Unspecified"
    country_code = state.get("country_code") or "us"
    stats = MarketStatistics.model_validate(state["market_statistics"])
    outlook = HiringOutlook.model_validate(state["hiring_outlook"])
    postings = [JobPosting.model_validate(p) for p in (state.get("relevant_postings") or [])]

    if stats.demand.unique_relevant_count == 0:
        fallback_brief = _build_fallback_market_brief(state, stats=stats, postings=postings)
        return {"draft_brief": fallback_brief.model_dump(), "current_stage": "validating_brief"}

    run_notes = assemble_run_notes(
        raw_request=state["raw_request"],
        clarifications=state.get("clarifications") or [],
        search_plan=state.get("search_plan"),
        search_attempts=state.get("search_attempts") or [],
        dedupe_stats=state.get("dedupe_stats") or {},
        stats=stats,
        assumptions=state.get("assumptions") or [],
        warnings=state.get("warnings") or [],
        errors=state.get("errors") or [],
    )

    attempts = int(state.get("brief_validation_attempts", 0))
    chosen_model = (
        deps.fallback() if (attempts >= 1 and deps.fallback() is not None) else deps.model()
    )
    prompt_payload = {
        "role": role,
        "location": location,
        "country_code": country_code,
        "computed_statistics": stats.model_dump(),
        "hiring_outlook": outlook.model_dump(),
        "evidence_catalog": [
            e.model_dump() for e in build_evidence_catalog(postings, limit_per_group=15)
        ],
        "prior_validation_errors": state.get("validation_errors") or [],
    }

    try:
        structured_llm = chosen_model.with_structured_output(BriefNarrative)
        narrative = BriefNarrative.model_validate(
            structured_llm.invoke(
                [
                    SystemMessage(content=BRIEF_GENERATION_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(prompt_payload)),
                ]
            )
        )
        draft = MarketBrief(
            role=role,
            location=location,
            country_code=country_code,
            executive_summary=narrative.executive_summary,
            statistics=stats,
            insights=narrative.insights,
            recommendations=narrative.recommendations,
            hiring_outlook=outlook,
            run_notes=run_notes,
        )
        return {"draft_brief": draft.model_dump(), "current_stage": "validating_brief"}
    except (ModelConfigurationError, Exception) as exc:
        fallback_brief = _build_fallback_market_brief(state, stats=stats, postings=postings)
        return {
            "draft_brief": fallback_brief.model_dump(),
            "warnings": [f"Brief LLM generation fell back to deterministic builder: {exc}"],
            "current_stage": "validating_brief",
        }


def validate_brief(state: ScoutState) -> dict[str, Any]:
    """Validate draft MarketBrief against computed stats, schemas, and real evidence IDs."""
    stats = MarketStatistics.model_validate(state["market_statistics"])
    postings = [JobPosting.model_validate(p) for p in (state.get("relevant_postings") or [])]
    attempts = int(state.get("brief_validation_attempts", 0))

    try:
        draft = MarketBrief.model_validate(state.get("draft_brief"))
        narrative = BriefNarrative(
            executive_summary=draft.executive_summary,
            insights=draft.insights,
            recommendations=draft.recommendations,
        )
        errors = validate_narrative_against_evidence(narrative, stats=stats, postings=postings)
        draft = draft.model_copy(update={"insights": narrative.insights})
    except Exception as exc:
        errors = [f"Pydantic schema validation failed: {exc}"]
        draft = None

    if not errors and draft is not None:
        has_warnings = bool(
            state.get("warnings")
            or state.get("errors")
            or stats.failed_batches_count > 0
            or stats.demand.unique_relevant_count == 0
        )
        final_status = "completed_with_warnings" if has_warnings else "completed"
        logger.info("Node validate_brief: passed status=%s", final_status)
        return {
            "final_brief": draft.model_dump(),
            "validation_errors": [],
            "status": final_status,
            "current_stage": "completed",
        }

    next_attempt = attempts + 1
    logger.warning("Node validate_brief: attempt=%d failed: %s", next_attempt, "; ".join(errors))
    if next_attempt >= 2:
        fallback = _build_fallback_market_brief(
            state, stats=stats, postings=postings, extra_warnings=errors
        )
        return {
            "final_brief": fallback.model_dump(),
            "validation_errors": errors,
            "brief_validation_attempts": next_attempt,
            "warnings": [
                f"Narrative validation failed after retries; used deterministic fallback: {'; '.join(errors)}"
            ],
            "status": "completed_with_warnings",
            "current_stage": "completed",
        }

    return {
        "validation_errors": errors,
        "brief_validation_attempts": next_attempt,
        "current_stage": "generating_brief",
    }
