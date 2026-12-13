# TalentScout AI — 2–3 Minute Demo Walkthrough Script

## 0:00–0:20 | Problem & Solution
- Introduce TalentScout AI: converts natural-language hiring requests into evidence-backed talent market briefs for Customer Success Managers.
- Core guarantee: every count, salary quartile, and skill frequency is computed deterministically from real job postings with traceable `posting_id` references.

## 0:20–0:50 | Modular Architecture & Typed State
- Show `app/main.py`, `app/api/v1/endpoints/`, `app/agents/scout_agent.py`, and `app/schemas/agent_state.py`.
- Walk through the 12-node `StateGraph` and its two core conditional gates: `assess_request` (clarity) and `process_postings` (bounded broadening `<= 2` vs. `Send` batch analysis).
- Point out `merge_postings` and `merge_batches` keyed reducers preventing lost updates across parallel workers.

## 0:50–1:25 | Clear vs. Ambiguous Request Behavior (HITL)
- Show `"Data Analyst, Bangalore"` running straight through `/api/v1/runs` with zero interruptions.
- Show `"Engineer, Texas"` pausing at `clarify_request` via `interrupt()` with **zero** Adzuna API calls made.
- Submit answers (`"Software Engineer"`, `"Austin, Texas"`, `"Mid-level"`) via `/api/v1/runs/{thread_id}/resume`: resumes the same `thread_id` via `Command(resume=...)`.

## 1:25–1:55 | Evidence-Backed Market Brief
- Walk through the Streamlit UI (`app/frontend/streamlit_app.py` → `api_client.py` → FastAPI) and JSON/Markdown downloads:
  - Executive summary + directional Hiring Outlook with supply disclosure.
  - Disclosed compensation median & IQR (predicted salaries excluded).
  - Normalized top skills table/chart and expandable `EvidenceReference` links.

## 1:55–2:25 | Tool Calling, Batching & Validation
- Show `app/tools/adzuna_tools.py` (`@tool(response_format="content_and_artifact")`) and `execute_tools` validating country/location/seniority constraints.
- Show `route_after_process_postings` (`Send`) sharding >200 postings and `app/services/report_service.py` validating IDs, confidence tags, and salary bounds.

## 2:25–2:50 | Failure Handling & Limitations
- Highlight offline regression suite (`uv run pytest -q`), secret-redacting logging (`app/logging_config.py`), and deterministic fallback briefs on 0 results or validation failures.
- Note honest limitations: in-memory checkpoints reset on restart, and postings measure employer demand rather than candidate supply.
