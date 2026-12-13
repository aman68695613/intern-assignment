# Architecture Overview

## Layer-Based Design

- `app/main.py` & `app/api/v1/endpoints/`: FastAPI entry point, lifespan, CORS, request logging, and versioned `/api/v1` routers (`scout.py`, `preferences.py`).
- `app/agents/scout_agent.py`: Explicit 12-node `StateGraph` with 5 conditional routing functions (`route_after_assess_request`, `route_after_plan_approval`, `route_after_fetch_agent`, `route_after_process_postings`, `route_after_validate_brief`).
- `app/agents/nodes.py` & `app/agents/prompts.py`: Direct top-level node functions (`GraphDeps` passed via `functools.partial`) and centralized task prompts.
- `app/services/scout_service.py`: Owns the compiled graph, `InMemorySaver`, `InMemoryStore`, and per-`thread_id` concurrency locks.
- `app/services/market_analysis.py`, `app/utils/salary.py`, `app/utils/skills.py`: Deterministic deduplication, relevance filtering, pooled annual salary percentiles, alias-normalized skill frequencies, confidence heuristics, and directional posting-side `HiringOutlook`.
- `app/services/report_service.py`: Evidence verification, bounded retry fallback, and single-source JSON/Markdown rendering.
- `app/tools/adzuna_tools.py`: Bounded `AdzunaClient` and `@tool(response_format="content_and_artifact")` keeping raw job payloads out of LLM message history.
- `app/frontend/`: Independent Streamlit UI (`streamlit_app.py`) calling FastAPI over HTTP via `api_client.py`.

## State, Reducers & Correctness Controls (`app/schemas/agent_state.py`)

- `ScoutState` tracks normalized requirements, clarification Q&A, `search_plan`, `messages` (`add_messages`), `raw_postings` (`merge_postings` keyed by `posting_id`), `batch_results` (`merge_batches` keyed by `batch_id`), `round_raw_baseline`, and `search_attempts`. Credentials and `Settings` are excluded from state.
- **Broadening & Tool Constraints**: `broaden_search` updates `round_raw_baseline` so `fetch_agent` measures collection per round rather than halting on earlier raw counts; `execute_tools` validates model-generated arguments against confirmed country, location, recency window, discipline, and mandatory seniority before invoking Adzuna.
- **Parallel Batching**: `route_after_process_postings` shards postings by `BATCH_SIZE` and `MAX_BATCH_CHARS` via LangGraph `Send("analyze_batch", ...)`, bounded by `threading.Semaphore(max_batch_concurrency)`.
