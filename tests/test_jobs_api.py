"""Tests for Adzuna client error handling, retries, partial coverage, and security."""

from __future__ import annotations

import httpx
import pytest

from app.tools.adzuna_tools import AdzunaAuthError, AdzunaClient, AdzunaRequestError
from tests.conftest import make_adzuna_results, make_mock_adzuna_client, make_test_settings


def test_adzuna_rejects_arbitrary_host() -> None:
    settings = make_test_settings(adzuna_base_url="https://evil.example.com/api")
    with pytest.raises(AdzunaRequestError):
        AdzunaClient(settings)


def test_adzuna_429_retries_then_succeeds() -> None:
    settings = make_test_settings()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"count": 10, "results": make_adzuna_results(3)})

    client = make_mock_adzuna_client(settings, handler)
    postings, attempt = client.search_jobs(title="Data Analyst", location="Bangalore", country="in")

    assert calls["n"] == 2
    assert attempt.status == "ok"
    assert len(postings) == 3


def test_adzuna_500_exhausts_retries_gracefully() -> None:
    settings = make_test_settings()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, text="Server error")

    client = make_mock_adzuna_client(settings, handler)
    postings, attempt = client.search_jobs(title="Data Analyst", location="Bangalore", country="in")

    assert calls["n"] == 3
    assert postings == []
    assert attempt.status == "error"
    assert "500" in (attempt.error_message or "")


def test_adzuna_timeout_redacts_credentials() -> None:
    settings = make_test_settings(
        adzuna_app_id="super-secret-id",
        adzuna_app_key="super-secret-key",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(
            "Timed out requesting https://api.adzuna.com?app_id=super-secret-id&app_key=super-secret-key",
            request=request,
        )

    client = make_mock_adzuna_client(settings, handler)
    postings, attempt = client.search_jobs(title="Data Analyst", location="Bangalore", country="in")

    assert postings == []
    assert attempt.status == "error"
    assert "super-secret-id" not in (attempt.error_message or "")
    assert "super-secret-key" not in (attempt.error_message or "")


def test_adzuna_401_does_not_retry() -> None:
    settings = make_test_settings()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="Unauthorized")

    client = make_mock_adzuna_client(settings, handler)
    with pytest.raises(AdzunaAuthError):
        client.search_jobs(title="Data Analyst", location="Bangalore", country="in")

    assert calls["n"] == 1
