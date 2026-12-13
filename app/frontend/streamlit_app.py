"""Independent Streamlit frontend communicating exclusively with FastAPI over HTTP."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

try:
    from app.frontend.api_client import ScoutApiClient
except ModuleNotFoundError:
    # Streamlit sets sys.path[0] to app/frontend/ instead of the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.frontend.api_client import ScoutApiClient

STAGE_LABELS = [
    ("understanding_request", "Understanding request"),
    ("awaiting_clarification", "Awaiting clarification"),
    ("planning_search", "Planning search"),
    ("awaiting_plan_approval", "Awaiting plan approval"),
    ("fetching_postings", "Fetching real postings"),
    ("analyzing_batches", "Analyzing batches"),
    ("generating_brief", "Generating brief"),
    ("validating_brief", "Validating brief"),
    ("completed", "Completed"),
    ("needs_input", "Needs input"),
    ("cancelled", "Cancelled"),
]


def _render_stage_status(view: dict[str, Any]) -> None:
    st.subheader("Agent Stage")
    cols = st.columns(2)
    cols[0].metric("Status", str(view.get("status", "")).replace("_", " ").title())
    cols[1].metric("Current Stage", str(view.get("current_stage", "")).replace("_", " ").title())
    stage_map = dict(STAGE_LABELS)
    current = str(view.get("current_stage", ""))
    st.caption(stage_map.get(current, current))


def _render_brief(brief: dict[str, Any], client: ScoutApiClient, thread_id: str) -> None:
    st.divider()
    st.header(f"Talent Market Brief: {brief['role']} — {brief['location']}")
    st.write(brief["executive_summary"])

    outlook = brief["hiring_outlook"]
    st.info(
        f"**Hiring Outlook:** {outlook['label']} (Confidence: {outlook['confidence']}) — "
        f"{outlook['reason']}\n\n*{outlook['uncertainty_disclosure']}*"
    )

    stats = brief["statistics"]
    d = stats["demand"]
    c = stats["compensation"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Unique Relevant Postings", d["unique_relevant_count"])
    m2.metric("Unique Employers", d["unique_employers_count"])
    if c.get("median") is not None:
        m3.metric("Annual Salary Median", f"{c['target_currency']} {c['median']:,.0f}")
    else:
        m3.metric("Annual Salary Median", "Unavailable")
    m4.metric("Salary Disclosure Rate", f"{c['disclosure_rate_pct']}%")

    if c.get("p25") is not None and c.get("p75") is not None:
        st.caption(
            f"Interquartile Range (P25–P75): {c['target_currency']} {c['p25']:,.0f} – "
            f"{c['target_currency']} {c['p75']:,.0f} across {c['usable_disclosed_count']} usable records."
        )
    else:
        st.caption(
            f"Compensation IQR unavailable ({c['usable_disclosed_count']} usable employer-disclosed records)."
        )

    top_skills = stats.get("top_skills") or []
    if top_skills:
        st.subheader("Top Requested Skills")
        skills_df = pd.DataFrame(
            [
                {
                    "Skill": s["skill"],
                    "Postings": s["posting_count"],
                    "% of Analyzed": s["percentage"],
                    "Required": s["required_count"],
                    "Preferred": s["preferred_count"],
                }
                for s in top_skills
            ]
        )
        st.dataframe(skills_df, use_container_width=True, hide_index=True)
        st.bar_chart(skills_df, x="Skill", y="Postings", sort=False)

    st.subheader("Evidence-Backed Insights")
    for ins in brief.get("insights") or []:
        with st.container(border=True):
            st.markdown(
                f"**{str(ins['dimension']).title()}** | Confidence: **{ins['confidence']}** | "
                f"Supporting: **{ins['supporting_postings']}/{ins['denominator']}** postings"
            )
            st.write(ins["finding"])
            if ins.get("caveat"):
                st.caption(f"Caveat: {ins['caveat']}")
            evidence = ins.get("evidence") or []
            if evidence:
                with st.expander("Source Evidence"):
                    for ref in evidence:
                        label = f"{ref['posting_id']} — {ref.get('title') or ''} ({ref.get('employer') or ''})"
                        if ref.get("source_url"):
                            st.markdown(f"- [{label}]({ref['source_url']})")
                        else:
                            st.markdown(f"- {label}")

    rec = brief["recommendations"]
    st.subheader("Recruiting Recommendations")
    st.markdown(f"- **Suggested Job Title:** {rec['suggested_job_title']}")
    if rec.get("suggested_salary_min") is not None and rec.get("suggested_salary_max") is not None:
        curr = rec.get("salary_currency") or c["target_currency"]
        period = rec.get("salary_period") or "annual"
        st.markdown(
            f"- **Suggested Salary Range:** {curr} "
            f"{rec['suggested_salary_min']:,.0f} – {rec['suggested_salary_max']:,.0f} ({period})"
        )
    else:
        st.markdown("- **Suggested Salary Range:** Unavailable from current evidence")
    if rec.get("salary_rationale"):
        st.markdown(f"- **Salary Rationale:** {rec['salary_rationale']}")
    if rec.get("top_skills_to_lead"):
        st.markdown(f"- **Skills to Lead With:** {', '.join(rec['top_skills_to_lead'])}")
    for item in rec.get("recruiting_recommendations") or []:
        st.markdown(f"- {item}")

    rn = brief["run_notes"]
    st.subheader("Run Notes & Methodology")
    st.markdown(f"- **Original Request:** {rn.get('original_request', '')}")
    st.markdown(
        f"- **Data Source:** {rn.get('data_source', 'Adzuna Jobs API')} "
        f"(`{rn.get('collection_timestamp', '')}`)"
    )
    st.markdown(
        f"- **Postings Pipeline:** {rn.get('raw_postings_count', 0)} raw -> "
        f"{rn.get('duplicate_postings_count', 0)} duplicates removed -> "
        f"{rn.get('excluded_postings_count', 0)} irrelevant excluded -> "
        f"{rn.get('unique_relevant_postings_count', 0)} unique relevant -> "
        f"{rn.get('analyzed_postings_count', 0)} analyzed"
    )
    clarifications = rn.get("clarifications") or []
    if clarifications:
        for item in clarifications:
            q_text = "; ".join(item.get("questions") or []) or "None"
            a_text = "; ".join(item.get("answers") or []) or "None"
            st.markdown(
                f"- **Clarification Round {item.get('round_number', 1)}:** "
                f"**Q:** {q_text} | **A:** {a_text}"
            )
    else:
        st.markdown("- **Clarifications:** None (request proceeded directly without pause)")
    if rn.get("assumptions"):
        st.markdown(f"- **Assumptions:** {'; '.join(rn['assumptions'])}")
    if rn.get("data_quality_limitations"):
        st.markdown(f"- **Limitations:** {'; '.join(rn['data_quality_limitations'])}")
    if rn.get("failures_and_warnings"):
        st.markdown(f"- **Warnings/Errors:** {'; '.join(rn['failures_and_warnings'])}")

    with st.expander("Raw Run Notes JSON"):
        st.json(rn)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Brief (JSON)",
        data=json.dumps(brief, indent=2),
        file_name="talentscout_brief.json",
        mime="application/json",
    )
    try:
        md_text = client.get_brief_markdown(thread_id)
    except httpx.HTTPError:
        md_text = ""
    if md_text:
        dl2.download_button(
            "Download Brief (Markdown)",
            data=md_text,
            file_name="talentscout_brief.md",
            mime="text/markdown",
        )


def _get_frontend_setting(key: str) -> str | None:
    """Resolve a frontend setting from environment variables first, then Streamlit secrets."""
    value = os.getenv(key)
    if value and value.strip():
        return value.strip()
    try:
        secret_val = st.secrets.get(key)
    except Exception:
        return None
    if isinstance(secret_val, str) and secret_val.strip():
        return secret_val.strip()
    return None


def main() -> None:
    st.set_page_config(page_title="TalentScout AI", layout="wide")
    st.title("TalentScout AI — Talent Market Scout")
    st.caption(
        "Evidence-backed recruiting intelligence from real job postings. "
        "Communicates with the FastAPI backend over HTTP."
    )

    client = ScoutApiClient(
        base_url=_get_frontend_setting("SCOUT_API_URL"),
        auth_token=_get_frontend_setting("SCOUT_API_TOKEN") or _get_frontend_setting("HF_TOKEN"),
    )

    with st.sidebar:
        st.header("Preferences (In-Memory Store)")
        st.caption(f"Backend: `{client.base_url}`")
        user_id = st.text_input("User Profile ID", value="default")
        try:
            prefs = client.get_preferences(user_id)
        except httpx.HTTPError as exc:
            st.warning(f"Backend unreachable at {client.base_url}: {exc}")
            prefs = {}

        pref_loc = st.text_input("Preferred Location", value=prefs.get("preferred_location") or "")
        pref_curr = st.text_input("Default Currency", value=prefs.get("default_currency") or "")
        pref_approval = st.checkbox(
            "Enable Search Plan Approval",
            value=bool(prefs.get("enable_plan_approval")),
        )
        pcol1, pcol2 = st.columns(2)
        if pcol1.button("Save Preferences"):
            try:
                client.save_preferences(
                    user_id,
                    {
                        "preferred_location": pref_loc.strip() or None,
                        "default_currency": pref_curr.strip().upper() or None,
                        "enable_plan_approval": pref_approval,
                    },
                )
                st.success("Preferences saved for this session.")
            except httpx.HTTPError as exc:
                st.error(f"Failed to save preferences: {exc}")
        if pcol2.button("Reset Preferences"):
            try:
                client.reset_preferences(user_id)
                st.info("Preferences cleared.")
            except httpx.HTTPError as exc:
                st.error(f"Failed to reset preferences: {exc}")

    if "run_view" not in st.session_state:
        st.session_state.run_view = None
    if "request_text" not in st.session_state:
        st.session_state.request_text = "Data Analyst, Bangalore"

    st.subheader("Hiring Request")
    ex_cols = st.columns(4)
    examples = [
        "Data Analyst, Bangalore",
        "Senior Backend Engineer, London",
        "Engineer, Texas",
        "AI Engineer, remote, India",
    ]
    for col, example in zip(ex_cols, examples, strict=True):
        if col.button(example, use_container_width=True):
            st.session_state.request_text = example

    with st.form("request_form"):
        req_input = st.text_area(
            "Natural-language hiring request",
            value=st.session_state.request_text,
            height=80,
        )
        c1, c2, c3, c4 = st.columns(4)
        opt_loc = c1.text_input("Location override (optional)")
        opt_sen = c2.text_input("Seniority (optional)")
        opt_curr = c3.text_input("Currency (optional)")
        opt_approve = c4.checkbox("Require plan approval", value=pref_approval)
        submitted = st.form_submit_button("Analyze Market", type="primary")

    if submitted and req_input.strip():
        st.session_state.request_text = req_input.strip()
        try:
            with st.spinner("Running TalentScout workflow..."):
                st.session_state.run_view = client.start_run(
                    {
                        "request": req_input.strip(),
                        "user_id": user_id,
                        "location": opt_loc.strip() or None,
                        "seniority": opt_sen.strip() or None,
                        "currency": opt_curr.strip().upper() or None,
                        "enable_plan_approval": opt_approve,
                    }
                )
        except httpx.HTTPError as exc:
            st.error(f"Backend request failed: {exc}")

    view: dict[str, Any] | None = st.session_state.run_view
    if view is None:
        return

    _render_stage_status(view)

    for w in view.get("warnings") or []:
        st.warning(w)
    for err in view.get("errors") or []:
        st.error(err)
    if view.get("needs_input_reason"):
        st.error(view["needs_input_reason"])

    thread_id = view["thread_id"]
    pending = view.get("pending_interrupt")

    if view.get("status") == "awaiting_clarification" and pending:
        st.subheader("Clarification Needed")
        reasons = pending.get("reasons") or []
        if reasons:
            st.caption("Why clarification is requested: " + "; ".join(reasons))
        questions = pending.get("questions") or []
        with st.form("clarification_form"):
            answers = [
                st.text_input(q, key=f"clarify_{thread_id}_{idx}")
                for idx, q in enumerate(questions)
            ]
            if st.form_submit_button("Submit Clarifications", type="primary"):
                try:
                    with st.spinner("Resuming workflow..."):
                        st.session_state.run_view = client.resume_run(
                            thread_id, {"answers": answers}
                        )
                    st.rerun()
                except httpx.HTTPError as exc:
                    st.error(f"Resume failed: {exc}")

    plan = view.get("search_plan")
    if plan:
        with st.expander("Search Plan", expanded=(view.get("status") == "awaiting_plan_approval")):
            st.json(plan)

    if view.get("status") == "awaiting_plan_approval" and pending and plan:
        st.subheader("Approve or Edit Search Plan")
        with st.form("plan_approval_form"):
            edit_title = st.text_input("Primary Title", value=plan.get("primary_title", ""))
            edit_variants = st.text_input(
                "Title Variants (comma-separated)",
                value=", ".join(plan.get("title_variants") or []),
            )
            edit_loc = st.text_input("Location", value=plan.get("location", ""))
            c_days, c_target = st.columns(2)
            edit_days = c_days.number_input(
                "Max Days Old",
                min_value=1,
                max_value=365,
                value=int(plan.get("max_days_old", 30)),
            )
            edit_target = c_target.number_input(
                "Target Postings",
                min_value=1,
                max_value=500,
                value=int(plan.get("target_postings", 100)),
            )
            b1, b2, b3 = st.columns(3)
            approve_btn = b1.form_submit_button("Approve Plan", type="primary")
            edit_btn = b2.form_submit_button("Apply Edits & Run")
            cancel_btn = b3.form_submit_button("Cancel Run")

        action_payload: dict[str, Any] | None = None
        if approve_btn:
            action_payload = {"action": "approve"}
        elif edit_btn:
            action_payload = {
                "action": "edit",
                "primary_title": edit_title.strip(),
                "title_variants": [v.strip() for v in edit_variants.split(",") if v.strip()],
                "location": edit_loc.strip(),
                "max_days_old": int(edit_days),
                "target_postings": int(edit_target),
            }
        elif cancel_btn:
            action_payload = {"action": "cancel"}

        if action_payload is not None:
            try:
                st.session_state.run_view = client.resume_run(thread_id, action_payload)
                st.rerun()
            except httpx.HTTPError as exc:
                st.error(f"Plan resume failed: {exc}")

    if view.get("final_brief") is not None:
        _render_brief(view["final_brief"], client, thread_id)


if __name__ == "__main__":
    main()
