# TalentScout AI — Talent Market Scout Agent

TalentScout AI turns natural-language hiring requests into evidence-backed talent market briefs using an explicit LangGraph `StateGraph`, LangChain structured outputs and `@tool` calling, real job advertisements from the Adzuna Jobs API, and deterministic Python market analytics.

## High-Level Workflow

1. **Intake & Ambiguity Gate (`assess_request` → `clarify_request`)**: Extracts role, location, country, seniority, and currency. Pauses via LangGraph `interrupt()` for 1–3 targeted questions when critical inputs are ambiguous, resuming the same `thread_id` with `Command(resume=...)`.
2. **Search Planning & Optional Approval (`plan_search` → `optional_plan_approval`)**: Builds a `SearchPlan`, with an optional second `interrupt()` when `ENABLE_PLAN_APPROVAL=true`.
3. **Bounded Tool Retrieval (`fetch_agent` ↔ `execute_tools`)**: LLM calls `@tool` `search_jobs` within confirmed constraints (`country`, `location`, `seniority`, `max_days_old`) and `MAX_TOOL_CALLS`.
4. **Deduplication & Bounded Broadening (`process_postings` → `broaden_search`)**: Deduplicates by provider ID and conservative description fingerprints; retries up to `MAX_SEARCH_RETRIES` (`2`) rounds using round-scoped targets when relevant postings fall below `MIN_RELEVANT_POSTINGS`.
5. **Parallel Batch Analysis & Aggregation (`analyze_batch` via `Send` → `aggregate_results`)**: Extracts skills/relevance in bounded parallel chunks, then computes demand, pooled compensation quartiles, skill frequencies, heuristic confidence tags, and a directional posting-side `HiringOutlook`.
6. **Brief Generation & Validation (`generate_brief` → `validate_brief`)**: Produces JSON and Markdown from one validated `MarketBrief` model, verifying `posting_id` evidence and computed stats with bounded retry and deterministic fallback.

## Compiled Graph Diagram

Generated directly from `build_scout_graph().get_graph().draw_mermaid()`:

```mermaid
graph TD;
	__start__([__start__])
	assess_request(assess_request)
	clarify_request(clarify_request)
	plan_search(plan_search)
	optional_plan_approval(optional_plan_approval)
	fetch_agent(fetch_agent)
	execute_tools(execute_tools)
	process_postings(process_postings)
	broaden_search(broaden_search)
	analyze_batch(analyze_batch)
	aggregate_results(aggregate_results)
	generate_brief(generate_brief)
	validate_brief(validate_brief)
	__end__([__end__])
	__start__ --> assess_request;
	assess_request -. needs_input .-> __end__;
	assess_request -.-> clarify_request;
	assess_request -.-> plan_search;
	clarify_request --> assess_request;
	plan_search --> optional_plan_approval;
	optional_plan_approval -. cancelled .-> __end__;
	optional_plan_approval -.-> fetch_agent;
	fetch_agent -.-> execute_tools;
	fetch_agent -.-> process_postings;
	execute_tools --> fetch_agent;
	process_postings -.-> broaden_search;
	process_postings -.-> analyze_batch;
	process_postings -.-> aggregate_results;
	broaden_search --> fetch_agent;
	analyze_batch --> aggregate_results;
	aggregate_results --> generate_brief;
	generate_brief --> validate_brief;
	validate_brief -.-> __end__;
	validate_brief -.-> generate_brief;
```

## Setup & Running (`uv`)

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
cp .env.example .env  # Add GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```

**Start FastAPI backend:**
```bash
uv run uvicorn app.main:app --reload
```

**Start Streamlit frontend (connects to FastAPI over HTTP via `SCOUT_API_URL`):**
```bash
uv run streamlit run app/frontend/streamlit_app.py
```

**Docker Compose:**
```bash
docker compose up --build
```

**LangGraph Studio (Local Agent Server):**
```bash
uv run langgraph dev --allow-blocking
```
- Local Agent Server API: `http://127.0.0.1:2024`
- Studio Web UI: `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`
- Configured via [`langgraph.json`](langgraph.json) (`talent_scout` graph). Pass `{"raw_request": "Engineer, Texas"}` in Studio Graph mode to test `interrupt()` pause/resume visually.

### Credentials & Key Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | — | Google Gemini API key |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | — | Adzuna Jobs API credentials |
| `LLM_MODEL` | `gemini-3.5-flash` | Configurable Gemini model |
| `TARGET_POSTINGS` / `MIN_RELEVANT_POSTINGS` | `100` / `30` | Collection target and broadening threshold |
| `MAX_SEARCH_RETRIES` / `MAX_TOOL_CALLS` | `2` / `15` | Broadening retry cap and global tool call budget |
| `BATCH_SIZE` / `MAX_BATCH_CONCURRENCY` | `40` / `3` | Parallel `Send` batch size and concurrency cap |
| `ENABLE_PLAN_APPROVAL` | `false` | Optional second HITL interrupt on search plan |
| `FX_RATES_JSON` | `{}` | Optional explicit FX rates (`{"GBP_USD": 1.27}`) |
| `LANGSMITH_TRACING` / `LANGSMITH_ENDPOINT` | `false` / `https://api.smith.langchain.com` | Optional LangSmith tracing toggle and API endpoint |
| `LANGSMITH_AGENT_ID` / `LANGSMITH_AGENT_ENVIRONMENT` | — / `local` | LangSmith agent-based addressing (`talent-scount-agent`, `local`) |
| `LOG_LEVEL` | `INFO` | Backend logging verbosity |

### API Endpoints (`/api/v1`)

`GET /health`, `GET /api/v1/graph`, `POST /api/v1/runs`, `GET /api/v1/runs/{thread_id}`, `POST /api/v1/runs/{thread_id}/resume`, `GET /api/v1/runs/{thread_id}/brief`, `GET /api/v1/runs/{thread_id}/brief.md`, `GET / PUT / DELETE /api/v1/preferences/{user_id}`.

## Testing & Verification

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Opt-in live smoke test and sample capture (requires `.env` credentials):
```bash
uv run pytest -m live -q
uv run python -m scripts.capture_samples
```

## Sample Runs & Known Limitations

- Two genuine live Adzuna sample runs are committed under [`samples/`](samples/README.md):
  - Clear request ([`samples/clear_request/`](samples/clear_request/brief.md)): `"Data Analyst, Bangalore"` — skips clarification (`questions_and_answers.json`: `[]`), 58 relevant postings analyzed across 48 employers.
  - Ambiguous request ([`samples/ambiguous_request/`](samples/ambiguous_request/brief.md)): `"Engineer, Texas"` — triggers Step 2 `interrupt()`, resumes the same `thread_id` (`"Software Engineer."`, `"Austin, Texas."`, `"Mid-level."`), 91 relevant postings analyzed across 54 employers.
- Offline synthetic test fixtures live under [`tests/fixtures/`](tests/fixtures/).
- `InMemorySaver` checkpoints and `InMemoryStore` preferences reset on process restart.
- Adzuna advertisements reflect active employer demand (and truncated job description snippets limit implicit skill recall), not candidate supply or time-to-hire.
- Cross-currency compensation records without explicit `FX_RATES_JSON` entries are excluded and disclosed.
