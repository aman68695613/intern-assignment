"""Versioned v1 API router registration."""

from fastapi import APIRouter

from app.api.v1.endpoints import preferences, scout

api_router = APIRouter()
api_router.include_router(scout.router)
api_router.include_router(preferences.router)
