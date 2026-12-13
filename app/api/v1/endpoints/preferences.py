"""Cross-thread user preference endpoints backed by LangGraph InMemoryStore."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.v1.endpoints.scout import ScoutServiceDep
from app.schemas.hiring import UserPreferences

router = APIRouter(prefix="/preferences", tags=["preferences"])


class PreferencesUpdateRequest(BaseModel):
    """Payload to update cross-thread user preferences."""

    default_currency: str | None = None
    preferred_location: str | None = None
    enable_plan_approval: bool | None = None


@router.get("/{user_id}", response_model=UserPreferences)
def get_preferences(
    user_id: str,
    svc: ScoutServiceDep,
) -> UserPreferences:
    return svc.get_preferences(user_id)


@router.put("/{user_id}", response_model=UserPreferences)
def save_preferences(
    user_id: str,
    body: PreferencesUpdateRequest,
    svc: ScoutServiceDep,
) -> UserPreferences:
    prefs = UserPreferences(
        user_id=user_id,
        default_currency=body.default_currency,
        preferred_location=body.preferred_location,
        enable_plan_approval=body.enable_plan_approval,
    )
    return svc.save_preferences(prefs)


@router.delete("/{user_id}", response_model=UserPreferences)
def reset_preferences(
    user_id: str,
    svc: ScoutServiceDep,
) -> UserPreferences:
    return svc.reset_preferences(user_id)
