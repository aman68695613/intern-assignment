"""Scout execution, HITL resume, brief download, and graph topology endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.schemas.market_brief import MarketBrief, RunStateView
from app.services.scout_service import RunConflictError, RunNotFoundError, ScoutService

router = APIRouter(tags=["scout"])


class StartRunRequest(BaseModel):
    """Payload to start a new talent market scout run."""

    request: str = Field(min_length=2, max_length=1000)
    user_id: str = Field(default="default", min_length=1, max_length=64)
    location: str | None = None
    seniority: str | None = None
    currency: str | None = None
    enable_plan_approval: bool | None = None


class ResumeRunRequest(BaseModel):
    """Payload to resume an interrupted run."""

    resume: Any


def get_scout_service(req: Request) -> ScoutService:
    """Resolve the process-lifetime ScoutService from FastAPI app state."""
    svc = getattr(req.app.state, "scout_service", None)
    if svc is None:
        svc = ScoutService()
        req.app.state.scout_service = svc
    return svc


ScoutServiceDep = Annotated[ScoutService, Depends(get_scout_service)]


@router.get("/graph")
def graph_info(svc: ScoutServiceDep) -> dict[str, str]:
    """Return the compiled LangGraph Mermaid diagram."""
    return {"mermaid": svc.get_mermaid()}


@router.post("/runs", response_model=RunStateView)
def start_run(
    body: StartRunRequest,
    svc: ScoutServiceDep,
) -> RunStateView:
    """Start a new market scout run on a unique thread_id."""
    return svc.start_run(
        raw_request=body.request,
        user_id=body.user_id,
        location_hint=body.location,
        seniority_hint=body.seniority,
        currency_hint=body.currency,
        enable_plan_approval=body.enable_plan_approval,
    )


@router.get("/runs/{thread_id}", response_model=RunStateView)
def get_run(
    thread_id: str,
    svc: ScoutServiceDep,
) -> RunStateView:
    """Retrieve the current checkpointed run state."""
    try:
        return svc.get_run(thread_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/runs/{thread_id}/resume", response_model=RunStateView)
def resume_run(
    thread_id: str,
    body: ResumeRunRequest,
    svc: ScoutServiceDep,
) -> RunStateView:
    """Resume an interrupted run on the same thread_id."""
    try:
        return svc.resume_run(thread_id, body.resume)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/runs/{thread_id}/brief", response_model=MarketBrief)
def get_brief(
    thread_id: str,
    svc: ScoutServiceDep,
) -> MarketBrief:
    """Retrieve the validated MarketBrief JSON for a completed run."""
    try:
        return svc.get_brief(thread_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/runs/{thread_id}/brief.md", response_class=PlainTextResponse)
def get_brief_markdown(
    thread_id: str,
    svc: ScoutServiceDep,
) -> PlainTextResponse:
    """Retrieve the Markdown market brief rendered from the validated MarketBrief."""
    try:
        return PlainTextResponse(
            content=svc.get_brief_markdown(thread_id), media_type="text/markdown"
        )
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
