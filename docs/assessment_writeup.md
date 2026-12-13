# TalentScout AI — Technical Assessment Write-Up

## 1. Architecture and Design Rationale

TalentScout AI is structured as a modular FastAPI + LangGraph application (`app/`) built around an explicit 12-node `StateGraph` (`app/agents/scout_agent.py`) that separates LLM semantic work from deterministic market calculations:

- **Intake & Ambiguity Gate**: `assess_request` extracts structured hiring fields (`IntakeAssessment`) and routes ambiguous requests to `clarify_request` before any jobs API call occurs.
- **Bounded Tool Calling & Broadening**: `fetch_agent` binds the typed `@tool` `search_jobs` (`app/tools/adzuna_tools.py`); `execute_tools` validates arguments against confirmed constraints (country, location, recency window, discipline, seniority), enforces `MAX_TOOL_CALLS`, and stores full postings in `ScoutState["raw_postings"]` while keeping `ToolMessage.content` compact. `process_postings` deduplicates/filters and routes to `broaden_search` (max 2 retries, tracking `round_raw_baseline` per round) when relevant volume is below `MIN_RELEVANT_POSTINGS`.
- **Map-Reduce & Deterministic Source of Truth**: `process_postings` fans out size- and character-bounded batches to `analyze_batch` via LangGraph `Send` (guarded by a concurrency semaphore and prompt-injection delimiters). Python computes pooled salary quartiles (`app/utils/salary.py`), skill frequencies (`app/utils/skills.py`), confidence tags, and proxy outlook (`app/services/market_analysis.py`), while `app/services/report_service.py` validates evidence IDs and numbers before emitting JSON and Markdown.

## 2. Human-in-the-Loop and Resume Behavior

Both pauses use LangGraph `interrupt()` and `Command(resume=...)` backed by `InMemorySaver`:

1. **Mandatory Clarification (`clarify_request`)**: Fires only when critical search inputs are missing/generic (e.g. `"Engineer, Texas"`), bounded by `MAX_CLARIFICATION_ROUNDS` (default 2) so repeated vague answers exit into `needs_input` without looping or inventing constraints.
2. **Optional Plan Approval (`optional_plan_approval`)**: Disabled by default (`ENABLE_PLAN_APPROVAL=false`) and toggleable per run or via `InMemoryStore` user preferences; users can approve, edit titles/targets, or cancel prior to fetching.

`ScoutService` (`app/services/scout_service.py`) protects each `thread_id` with a non-blocking lock, returning HTTP `409` on conflicting resumes.

## 3. Failure Modes and Honest Limitations

- **API & LLM Faults**: `AdzunaClient` retries HTTP 429 (`Retry-After`), 5xx, and timeouts with backoff, fails fast on 401/403, redacts secrets from logs (`app/logging_config.py`), and preserves partial results. Failed batches are recorded in `RunNotes` and lower confidence rather than being hidden.
- **Supply Blindness & FX Scope**: Adzuna postings measure advertised employer demand rather than candidate supply or time-to-hire; hiring outlook is strictly directional, and unconfigured foreign currencies are excluded and disclosed.
- **Process-Scoped State**: `InMemorySaver` and `InMemoryStore` reset on restart; genuine live sample outputs are committed under `samples/` (`Data Analyst, Bangalore` and `Engineer, Texas`).

## 4. Next Steps with Additional Time

1. Replace `InMemorySaver`/`InMemoryStore` with PostgreSQL persistence (`langgraph-checkpoint-postgres`) and add FastAPI authentication/rate limiting.
2. Integrate a timestamped FX rate cache for multi-currency briefs.
3. Stream `graph.stream(..., version="v2")` events over SSE so Streamlit shows live node progress during long fetches.
