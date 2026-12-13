"""Tests for genuine LangGraph interrupt() clarification, plan approval, and /api/v1 endpoints."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from app.agents.nodes import GraphDeps
from app.main import create_app
from app.services.scout_service import ScoutService
from tests.conftest import (
    FakeChatModel,
    make_adzuna_results,
    make_mock_adzuna_client,
    make_test_settings,
)


def test_ambiguous_request_interrupts_before_any_api_call_and_resumes_same_thread() -> None:
    settings = make_test_settings(min_relevant_postings=3)
    api_calls: list[str] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        api_calls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "count": 20,
                "results": make_adzuna_results(
                    6, title="Software Engineer", location="Austin, Texas"
                ),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )

    paused = svc.start_run(raw_request="Engineer, Texas")
    assert paused.status == "awaiting_clarification"
    assert paused.pending_interrupt is not None
    assert len(paused.pending_interrupt["questions"]) == 3
    assert api_calls == []

    resumed = svc.resume_run(
        paused.thread_id,
        {"answers": ["Software Engineer.", "Austin, Texas.", "Mid-level."]},
    )
    assert resumed.status == "completed"
    assert len(api_calls) == 1
    assert resumed.final_brief is not None
    assert resumed.final_brief.role == "Software Engineer"
    assert len(resumed.final_brief.run_notes.clarifications) == 1


def test_vague_clarification_answers_do_not_infinite_loop() -> None:
    settings = make_test_settings(max_clarification_rounds=2)
    api_calls: list[str] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        api_calls.append(str(request.url))
        return httpx.Response(200, json={"count": 0, "results": []})

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )

    r1 = svc.start_run(raw_request="Engineer, Texas")
    assert r1.status == "awaiting_clarification"

    r2 = svc.resume_run(r1.thread_id, {"answers": ["idk", "anything", "not sure"]})
    assert r2.status == "awaiting_clarification"

    r3 = svc.resume_run(r2.thread_id, {"answers": ["whatever", "anywhere", "none"]})
    assert r3.status == "needs_input"
    assert r3.needs_input_reason is not None
    assert api_calls == []


def test_different_threads_do_not_share_state() -> None:
    settings = make_test_settings(min_relevant_postings=2)

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 5,
                "results": make_adzuna_results(4, title="Data Analyst", location="Bangalore"),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )

    t1 = svc.start_run(raw_request="Engineer, Texas")
    t2 = svc.start_run(raw_request="Data Analyst, Bangalore")

    assert t1.thread_id != t2.thread_id
    assert t1.status == "awaiting_clarification"
    assert t2.status == "completed"
    assert svc.get_run(t1.thread_id).status == "awaiting_clarification"


def test_optional_plan_approval_edit_and_cancel() -> None:
    settings = make_test_settings(enable_plan_approval=True, min_relevant_postings=2)
    api_calls: list[str] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        api_calls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "count": 5,
                "results": make_adzuna_results(4, title="Analytics Engineer", location="Bangalore"),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )

    p_cancel = svc.start_run(raw_request="Data Analyst, Bangalore")
    assert p_cancel.status == "awaiting_plan_approval"
    cancelled = svc.resume_run(p_cancel.thread_id, {"action": "cancel"})
    assert cancelled.status == "cancelled"
    assert api_calls == []

    p_edit = svc.start_run(raw_request="Data Analyst, Bangalore")
    assert p_edit.status == "awaiting_plan_approval"
    completed = svc.resume_run(
        p_edit.thread_id,
        {
            "action": "edit",
            "primary_title": "Analytics Engineer",
            "target_postings": 25,
        },
    )
    assert completed.status == "completed"
    assert len(api_calls) == 1
    assert completed.search_plan is not None
    assert completed.search_plan.primary_title == "Analytics Engineer"
    assert completed.search_plan.revision == 2


def test_fastapi_v1_endpoints_and_invalid_resume_conflict() -> None:
    settings = make_test_settings(min_relevant_postings=2)

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 5,
                "results": make_adzuna_results(
                    4, title="Software Engineer", location="Austin, Texas"
                ),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )
    fastapi_app = create_app(svc)
    client = TestClient(fastapi_app)

    assert client.get("/health").status_code == 200
    assert "assess_request" in client.get("/api/v1/graph").json()["mermaid"]

    start_resp = client.post("/api/v1/runs", json={"request": "Engineer, Texas"})
    assert start_resp.status_code == 200
    data = start_resp.json()
    tid = data["thread_id"]
    assert data["status"] == "awaiting_clarification"

    assert client.get(f"/api/v1/runs/{tid}").status_code == 200

    resume_resp = client.post(
        f"/api/v1/runs/{tid}/resume",
        json={"resume": {"answers": ["Software Engineer", "Austin, Texas", "Mid-level"]}},
    )
    assert resume_resp.status_code == 200
    assert resume_resp.json()["status"] == "completed"

    conflict_resp = client.post(
        f"/api/v1/runs/{tid}/resume", json={"resume": {"answers": ["again"]}}
    )
    assert conflict_resp.status_code == 409

    brief_json = client.get(f"/api/v1/runs/{tid}/brief")
    brief_md = client.get(f"/api/v1/runs/{tid}/brief.md")
    assert brief_json.status_code == 200
    assert brief_md.status_code == 200
    assert "Talent Market Brief" in brief_md.text

    pref_put = client.put("/api/v1/preferences/test_user", json={"default_currency": "GBP"})
    assert pref_put.status_code == 200
    assert client.get("/api/v1/preferences/test_user").json()["default_currency"] == "GBP"
    assert client.delete("/api/v1/preferences/test_user").json()["default_currency"] is None


def test_frontend_api_client_uses_v1_endpoints(monkeypatch) -> None:
    from app.frontend.api_client import ScoutApiClient

    settings = make_test_settings(min_relevant_postings=2)

    def adzuna_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 4,
                "results": make_adzuna_results(4, title="Data Analyst", location="Bangalore"),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, adzuna_handler),
        )
    )
    test_client = TestClient(create_app(svc))

    def fake_request(method: str, url: str, **kwargs):
        path = url.replace("http://localhost:8000", "")
        return test_client.request(
            method, path, **{k: v for k, v in kwargs.items() if k != "timeout"}
        )

    monkeypatch.setattr(httpx, "get", lambda url, **kw: fake_request("GET", url, **kw))
    monkeypatch.setattr(httpx, "post", lambda url, **kw: fake_request("POST", url, **kw))
    monkeypatch.setattr(httpx, "put", lambda url, **kw: fake_request("PUT", url, **kw))
    monkeypatch.setattr(httpx, "delete", lambda url, **kw: fake_request("DELETE", url, **kw))

    api_client = ScoutApiClient("http://localhost:8000")
    assert api_client.health() == {"status": "ok"}
    run = api_client.start_run({"request": "Data Analyst, Bangalore"})
    assert run["status"] == "completed"
    md = api_client.get_brief_markdown(run["thread_id"])
    assert "Talent Market Brief" in md


def test_frontend_api_client_sends_hf_bearer_token(monkeypatch) -> None:
    from app.frontend.api_client import ScoutApiClient

    captured_headers: list[dict[str, str] | None] = []

    class DummyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"status": "ok"}

    def fake_get(url: str, **kwargs):
        captured_headers.append(kwargs.get("headers"))
        return DummyResponse()

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_123")

    client = ScoutApiClient("https://example.hf.space")
    assert client.health() == {"status": "ok"}
    assert captured_headers == [{"Authorization": "Bearer hf_test_secret_123"}]
