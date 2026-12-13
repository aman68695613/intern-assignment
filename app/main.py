"""Minimal FastAPI entry point for TalentScout AI."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import api_router
from app.config import get_settings
from app.logging_config import get_logger, setup_logging
from app.services.scout_service import ScoutService

logger = get_logger(__name__)


def create_app(service: ScoutService | None = None) -> FastAPI:
    """Build the FastAPI application with process-lifetime ScoutService and v1 routers."""
    setup_logging(service.settings if service is not None else get_settings())

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not hasattr(application.state, "scout_service"):
            application.state.scout_service = service or ScoutService()
        logger.info("TalentScout AI FastAPI backend started.")
        yield
        logger.info("TalentScout AI FastAPI backend shutting down.")

    application = FastAPI(
        title="TalentScout AI API",
        version="0.1.0",
        description="Evidence-backed Talent Market Scout Agent powered by LangGraph and Adzuna.",
        lifespan=lifespan,
    )
    if service is not None:
        application.state.scout_service = service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def log_http_requests(request: Request, call_next: Any):
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.exception(
                "Unhandled HTTP error: %s %s (%.1fms)",
                request.method,
                request.url.path,
                elapsed_ms,
            )
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "HTTP %s %s -> %d (%.1fms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    application.include_router(api_router, prefix="/api/v1")

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
