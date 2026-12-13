"""HTTP client for communicating with the TalentScout FastAPI v1 backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


def get_api_base_url() -> str:
    """Return configured backend URL without importing backend settings or credentials."""
    return os.getenv("SCOUT_API_URL", "http://localhost:8000").strip().rstrip("/")


def get_api_auth_token() -> str | None:
    """Return optional Bearer token (e.g. HF_TOKEN for private Hugging Face Spaces)."""
    token = (os.getenv("SCOUT_API_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    return token or None


class ScoutApiClient:
    """Thin HTTP wrapper around the /api/v1 FastAPI endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 120.0,
        auth_token: str | None = None,
    ) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout
        self.auth_token = (
            auth_token.strip() or None if auth_token is not None else get_api_auth_token()
        )

    def _request_kwargs(self, timeout: float) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"timeout": timeout}
        if self.auth_token:
            kwargs["headers"] = {"Authorization": f"Bearer {self.auth_token}"}
        return kwargs

    def health(self) -> dict[str, Any]:
        resp = httpx.get(f"{self.base_url}/health", **self._request_kwargs(5.0))
        resp.raise_for_status()
        return resp.json()

    def start_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.base_url}/api/v1/runs",
            json=payload,
            **self._request_kwargs(self.timeout),
        )
        resp.raise_for_status()
        return resp.json()

    def get_run(self, thread_id: str) -> dict[str, Any]:
        resp = httpx.get(
            f"{self.base_url}/api/v1/runs/{thread_id}",
            **self._request_kwargs(30.0),
        )
        resp.raise_for_status()
        return resp.json()

    def resume_run(self, thread_id: str, resume_payload: Any) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.base_url}/api/v1/runs/{thread_id}/resume",
            json={"resume": resume_payload},
            **self._request_kwargs(self.timeout),
        )
        resp.raise_for_status()
        return resp.json()

    def get_brief_markdown(self, thread_id: str) -> str:
        resp = httpx.get(
            f"{self.base_url}/api/v1/runs/{thread_id}/brief.md",
            **self._request_kwargs(30.0),
        )
        resp.raise_for_status()
        return resp.text

    def get_preferences(self, user_id: str) -> dict[str, Any]:
        resp = httpx.get(
            f"{self.base_url}/api/v1/preferences/{user_id}",
            **self._request_kwargs(10.0),
        )
        resp.raise_for_status()
        return resp.json()

    def save_preferences(self, user_id: str, prefs: dict[str, Any]) -> dict[str, Any]:
        resp = httpx.put(
            f"{self.base_url}/api/v1/preferences/{user_id}",
            json=prefs,
            **self._request_kwargs(10.0),
        )
        resp.raise_for_status()
        return resp.json()

    def reset_preferences(self, user_id: str) -> dict[str, Any]:
        resp = httpx.delete(
            f"{self.base_url}/api/v1/preferences/{user_id}",
            **self._request_kwargs(10.0),
        )
        resp.raise_for_status()
        return resp.json()
