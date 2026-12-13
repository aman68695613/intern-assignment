# Sample Runs

Both required live sample runs have been executed end-to-end against Gemini and the real Adzuna Jobs API via `scripts/capture_samples.py`:

- [`samples/clear_request/`](clear_request/brief.md): `"Data Analyst, Bangalore"` (`in`) — proceeded straight through without interrupting (`questions_and_answers.json`: `[]`), retrieving 136 raw postings and analyzing 58 unique relevant postings across 48 employers.
- [`samples/ambiguous_request/`](ambiguous_request/brief.md): `"Engineer, Texas"` (`us`) — paused at `clarify_request` via `interrupt()` with 0 API calls prior to clarification, resumed the same `thread_id` with `"Software Engineer."`, `"Austin, Texas."`, `"Mid-level."`, and analyzed 91 unique relevant postings across 54 employers.

Each folder contains:
- `request.json` — input request payload
- `questions_and_answers.json` — clarification rounds (empty `[]` for clear requests)
- `search_plan.json` — active `SearchPlan`
- `run_metadata.json` — `thread_id`, Adzuna `search_attempts`, pipeline counts, and warnings/errors
- `brief.json` and `brief.md` — canonical JSON and Markdown briefs from the same validated `MarketBrief`
- `evidence.json` — real `EvidenceReference` citations with `posting_id` and Adzuna URLs

## Regenerating Live Samples

1. Copy `.env.example` to `.env` and populate `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`.
2. Run:

```bash
uv run python -m scripts.capture_samples
```

Offline synthetic test fixtures used by the automated test suite live separately under `tests/fixtures/`.
