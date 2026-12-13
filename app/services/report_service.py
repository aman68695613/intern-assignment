"""Brief validation, deterministic fallback generation, and JSON/Markdown rendering."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from app.schemas.hiring import Clarification, SearchAttemptRecord, SearchPlan
from app.schemas.job import JobPosting
from app.schemas.market_brief import (
    BriefNarrative,
    EvidenceReference,
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    MarketStatistics,
    Recommendations,
    RunNotes,
)


def build_evidence_catalog(
    postings: list[JobPosting],
    limit_per_group: int = 12,
) -> list[EvidenceReference]:
    """Build a bounded catalog of real EvidenceReference records for prompting and fallback."""
    refs: list[EvidenceReference] = []
    for posting in postings[:limit_per_group]:
        snippet = posting.description.strip().replace("\n", " ")[:180]
        refs.append(
            EvidenceReference(
                posting_id=posting.posting_id,
                title=posting.title,
                employer=posting.employer,
                source_url=posting.source_url,
                excerpt=snippet or None,
            )
        )
    return refs


def build_deterministic_brief(
    *,
    role: str,
    location: str,
    country_code: str,
    stats: MarketStatistics,
    outlook: HiringOutlook,
    postings: list[JobPosting],
    run_notes: RunNotes,
    is_fallback: bool = False,
) -> MarketBrief:
    """Create a validated MarketBrief deterministically from computed statistics."""
    demand = stats.demand
    comp = stats.compensation
    posting_map = {p.posting_id: p for p in postings}

    def refs_for_ids(ids: list[str], limit: int = 3) -> list[EvidenceReference]:
        out: list[EvidenceReference] = []
        for pid in ids:
            p = posting_map.get(pid)
            if p is not None:
                out.append(
                    EvidenceReference(
                        posting_id=p.posting_id,
                        title=p.title,
                        employer=p.employer,
                        source_url=p.source_url,
                        excerpt=p.description.strip().replace("\n", " ")[:140] or None,
                    )
                )
            if len(out) >= limit:
                break
        return out

    all_ids = [p.posting_id for p in postings[:3]]
    top_skill_names = [s.skill for s in stats.top_skills[:5]]

    if demand.unique_relevant_count == 0:
        summary = (
            f"No unique relevant job postings were retrieved for {role} in {location} "
            f"({country_code.upper()}) across the executed searches. "
            "Market demand, compensation, and skills benchmarks cannot be established from the available data."
        )
    else:
        comp_phrase = (
            f"Employer-disclosed annual compensation has a median of {comp.target_currency} "
            f"{comp.median:,.0f} (IQR {comp.p25:,.0f}–{comp.p75:,.0f}) across {comp.usable_disclosed_count} usable records."
            if comp.median is not None and comp.p25 is not None and comp.p75 is not None
            else "Employer-disclosed salary data was insufficient to establish a reliable compensation range."
        )
        summary = (
            f"Analysis of {demand.unique_relevant_count} unique relevant postings across "
            f"{demand.unique_employers_count} employers shows active posting-side demand for {role} "
            f"in {location}. {comp_phrase}"
        )

    insights: list[MarketInsight] = [
        MarketInsight(
            dimension="demand",
            finding=(
                f"Identified {demand.unique_relevant_count} unique relevant postings from "
                f"{demand.unique_employers_count} distinct employers; {demand.posted_last_14_days} "
                f"({demand.posted_last_14_days_pct}%) were posted within the last 14 days."
            ),
            confidence=stats.demand_confidence,
            supporting_postings=demand.unique_relevant_count,
            denominator=demand.unique_relevant_count,
            evidence=refs_for_ids(all_ids),
            caveat="Sampled postings reflect job-board advertisements rather than total open roles.",
        )
    ]

    if comp.median is not None and comp.p25 is not None and comp.p75 is not None:
        comp_finding = (
            f"Usable employer-disclosed annual pay (n={comp.usable_disclosed_count}, "
            f"{comp.disclosure_rate_pct}% disclosure rate) centers at a median of "
            f"{comp.target_currency} {comp.median:,.0f}, with an interquartile range of "
            f"{comp.target_currency} {comp.p25:,.0f} to {comp.p75:,.0f}."
        )
    else:
        comp_finding = (
            f"Only {comp.usable_disclosed_count} usable employer-disclosed annual salary records "
            f"were available ({comp.disclosure_rate_pct}% disclosure rate), which is insufficient for a reliable benchmark."
        )

    salary_posting_ids = [
        p.posting_id
        for p in postings
        if (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted
    ]
    insights.append(
        MarketInsight(
            dimension="compensation",
            finding=comp_finding,
            confidence=stats.compensation_confidence,
            supporting_postings=comp.usable_disclosed_count,
            denominator=demand.unique_relevant_count,
            evidence=refs_for_ids(salary_posting_ids or all_ids),
            caveat=(
                f"Excluded {comp.predicted_excluded_count} provider-predicted salaries."
                if comp.predicted_excluded_count > 0
                else None
            ),
        )
    )

    if stats.top_skills:
        lead = stats.top_skills[0]
        skills_summary = ", ".join(
            f"{s.skill} ({s.posting_count}/{demand.analyzed_relevant_count}, {s.percentage}%)"
            for s in stats.top_skills[:5]
        )
        insights.append(
            MarketInsight(
                dimension="skills",
                finding=f"Most frequently requested skills: {skills_summary}.",
                confidence=stats.skills_confidence,
                supporting_postings=lead.posting_count,
                denominator=demand.analyzed_relevant_count,
                evidence=refs_for_ids(lead.supporting_posting_ids),
                caveat="Counts reflect explicitly stated skills in analyzed job descriptions.",
            )
        )

    use_salary_rec = (
        comp.usable_disclosed_count >= 5 and comp.p25 is not None and comp.p75 is not None
    )
    rec_notes: list[str] = []
    if top_skill_names:
        rec_notes.append(
            f"Lead job descriptions with core market expectations: {', '.join(top_skill_names[:4])}."
        )
    if comp.disclosure_rate_pct < 30.0:
        rec_notes.append(
            "Consider publishing a transparent pay band, as low market salary disclosure can differentiate listings."
        )
    if demand.unique_employers_count >= 10:
        rec_notes.append(
            f"Calibrate outreach against {demand.unique_employers_count} competing hiring employers in {location}."
        )
    if not rec_notes:
        rec_notes.append(
            "Broaden sourcing channels or refine title targeting due to limited posting evidence."
        )

    recommendations = Recommendations(
        suggested_job_title=demand.title_distribution[0].name
        if demand.title_distribution
        else role,
        suggested_salary_min=comp.p25 if use_salary_rec else None,
        suggested_salary_max=comp.p75 if use_salary_rec else None,
        salary_currency=comp.target_currency if use_salary_rec else None,
        salary_period="annual" if use_salary_rec else None,
        salary_rationale=(
            f"Anchored to the observed employer-disclosed interquartile range (P25–P75) across {comp.usable_disclosed_count} postings."
            if use_salary_rec
            else "Omitted because usable employer-disclosed compensation records are insufficient."
        ),
        top_skills_to_lead=top_skill_names,
        recruiting_recommendations=rec_notes,
    )

    updated_notes = run_notes.model_copy(update={"is_deterministic_fallback": is_fallback})
    return MarketBrief(
        role=role,
        location=location,
        country_code=country_code,
        executive_summary=summary,
        statistics=stats,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        run_notes=updated_notes,
    )


def validate_narrative_against_evidence(
    narrative: BriefNarrative,
    *,
    stats: MarketStatistics,
    postings: list[JobPosting],
) -> list[str]:
    """Validate LLM-generated narrative against deterministic stats and real posting IDs."""
    errors: list[str] = []
    valid_ids = {p.posting_id for p in postings}
    posting_map = {p.posting_id: p for p in postings}
    comp = stats.compensation
    demand = stats.demand

    if not narrative.insights:
        errors.append("Brief must contain at least one MarketInsight.")

    for idx, insight in enumerate(narrative.insights):
        if (
            insight.denominator > max(demand.unique_relevant_count, 1)
            and demand.unique_relevant_count > 0
        ):
            errors.append(
                f"Insight[{idx}] denominator ({insight.denominator}) exceeds unique relevant postings ({demand.unique_relevant_count})."
            )
        if insight.supporting_postings > insight.denominator and insight.denominator > 0:
            errors.append(
                f"Insight[{idx}] supporting_postings ({insight.supporting_postings}) exceeds denominator ({insight.denominator})."
            )
        for ref in insight.evidence:
            if ref.posting_id not in valid_ids:
                errors.append(
                    f"Insight[{idx}] cites unknown posting_id '{ref.posting_id}' not present in retrieved records."
                )

        dim = insight.dimension.lower()
        if ("demand" in dim or "volume" in dim) and insight.confidence != stats.demand_confidence:
            errors.append(
                f"Demand insight confidence '{insight.confidence}' disagrees with calculated '{stats.demand_confidence}'."
            )
        elif (
            "comp" in dim or "salary" in dim or "pay" in dim
        ) and insight.confidence != stats.compensation_confidence:
            errors.append(
                f"Compensation insight confidence '{insight.confidence}' disagrees with calculated '{stats.compensation_confidence}'."
            )
        elif "skill" in dim and insight.confidence != stats.skills_confidence:
            errors.append(
                f"Skills insight confidence '{insight.confidence}' disagrees with calculated '{stats.skills_confidence}'."
            )

    rec = narrative.recommendations
    if comp.usable_disclosed_count == 0:
        if rec.suggested_salary_min is not None or rec.suggested_salary_max is not None:
            errors.append("Salary recommendations must be null when usable_disclosed_count is 0.")
    else:
        if rec.salary_currency and rec.salary_currency.upper() != comp.target_currency.upper():
            errors.append(
                f"Recommended salary currency '{rec.salary_currency}' does not match '{comp.target_currency}'."
            )
        if (
            rec.suggested_salary_min is not None
            and comp.p25 is not None
            and rec.suggested_salary_min < comp.p25 * 0.5
        ):
            errors.append("suggested_salary_min is unrealistically below observed P25.")
        if (
            rec.suggested_salary_max is not None
            and comp.p75 is not None
            and rec.suggested_salary_max > comp.p75 * 1.5
        ):
            errors.append("suggested_salary_max is unrealistically above observed P75.")

    summary_nums = re.findall(r"\b\d{4,}\b", narrative.executive_summary.replace(",", ""))
    allowed_big_nums = {
        int(round(v))
        for v in (
            comp.median,
            comp.p25,
            comp.p75,
            demand.api_reported_max_count,
            demand.raw_fetched_count,
            demand.unique_relevant_count,
        )
        if v is not None
    }
    for num_str in summary_nums:
        val = int(num_str)
        if 1900 <= val <= 2100:
            continue
        if val not in allowed_big_nums and val > max(demand.raw_fetched_count, 500):
            errors.append(
                f"Executive summary cites unverified number '{val}' not grounded in computed statistics."
            )

    for insight in narrative.insights:
        for ref in insight.evidence:
            p = posting_map.get(ref.posting_id)
            if p is not None:
                ref.title = ref.title or p.title
                ref.employer = ref.employer or p.employer
                ref.source_url = ref.source_url or p.source_url

    return errors


def assemble_run_notes(
    *,
    raw_request: str,
    clarifications: list[dict],
    search_plan: dict | None,
    search_attempts: list[dict],
    dedupe_stats: dict,
    stats: MarketStatistics,
    assumptions: list[str],
    warnings: list[str],
    errors: list[str],
    is_fallback: bool = False,
) -> RunNotes:
    """Assemble RunNotes Pydantic model from state artifacts."""
    parsed_clarifications = [Clarification.model_validate(c) for c in clarifications]
    parsed_plan = SearchPlan.model_validate(search_plan) if search_plan else None
    parsed_attempts = [SearchAttemptRecord.model_validate(a) for a in search_attempts]

    all_assumptions = list(
        dict.fromkeys([*(parsed_plan.assumptions if parsed_plan else []), *assumptions])
    )
    all_warnings = list(dict.fromkeys([*warnings, *errors]))

    limitations: list[str] = []
    if stats.demand.unique_relevant_count < 30:
        limitations.append(
            f"Sample size is small ({stats.demand.unique_relevant_count} unique relevant postings)."
        )
    if stats.compensation.disclosure_rate_pct < 25.0:
        limitations.append(
            f"Low employer salary disclosure rate ({stats.compensation.disclosure_rate_pct}%)."
        )
    if stats.failed_batches_count > 0:
        limitations.append(
            f"{stats.failed_batches_count} of {stats.total_batches_count} analysis batches failed."
        )
    limitations.append("Adzuna postings reflect active advertised demand, not candidate supply.")

    return RunNotes(
        original_request=raw_request,
        clarifications=parsed_clarifications,
        search_plan=parsed_plan,
        search_attempts=parsed_attempts,
        raw_postings_count=dedupe_stats.get("raw_count", stats.demand.raw_fetched_count),
        duplicate_postings_count=dedupe_stats.get("duplicate_count", stats.demand.duplicate_count),
        excluded_postings_count=stats.demand.excluded_irrelevant_count,
        unique_relevant_postings_count=stats.demand.unique_relevant_count,
        analyzed_postings_count=stats.demand.analyzed_relevant_count,
        failed_batches_count=stats.failed_batches_count,
        exclusions_summary=dedupe_stats.get("exclusion_reasons", [])[:10],
        assumptions=all_assumptions,
        data_source="Adzuna Jobs API",
        collection_timestamp=datetime.now(UTC).isoformat(),
        failures_and_warnings=all_warnings,
        data_quality_limitations=limitations,
        is_deterministic_fallback=is_fallback,
    )


def render_brief_json(brief: MarketBrief) -> str:
    """Serialize a validated MarketBrief to canonical JSON."""
    return json.dumps(brief.model_dump(mode="json"), indent=2)


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render Markdown directly from a validated MarketBrief object."""
    d = brief.statistics.demand
    c = brief.statistics.compensation
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location} ({brief.country_code.upper()})",
        "",
        "## Executive Summary",
        "",
        brief.executive_summary,
        "",
        "## Hiring Outlook",
        "",
        f"- **Outlook:** {brief.hiring_outlook.label} (Confidence: {brief.hiring_outlook.confidence})",
        f"- **Reason:** {brief.hiring_outlook.reason}",
        f"- **Disclosure:** {brief.hiring_outlook.uncertainty_disclosure}",
        "",
        "## Market Snapshot",
        "",
        f"- **Unique Relevant Postings:** {d.unique_relevant_count}",
        f"- **Successfully Analyzed Postings:** {d.analyzed_relevant_count}",
        f"- **Unique Employers:** {d.unique_employers_count}",
        f"- **Posted in Last 7 Days:** {d.posted_last_7_days} ({d.posted_last_7_days_pct}%)",
        f"- **Posted in Last 14 Days:** {d.posted_last_14_days} ({d.posted_last_14_days_pct}%)",
        f"- **Raw Postings Fetched:** {d.raw_fetched_count} (Duplicates removed: {d.duplicate_count}, Excluded: {d.excluded_irrelevant_count})",
    ]
    if d.api_reported_max_count is not None:
        lines.append(
            f"- **Max API-Reported Match Count (Single Query):** {d.api_reported_max_count}"
        )

    lines.extend(["", "## Compensation Analysis", ""])
    if c.median is not None and c.p25 is not None and c.p75 is not None:
        lines.extend(
            [
                f"- **Target Currency / Period:** {c.target_currency} ({c.target_period})",
                f"- **Median Salary:** {c.target_currency} {c.median:,.2f}",
                f"- **Interquartile Range (P25 – P75):** {c.target_currency} {c.p25:,.2f} – {c.target_currency} {c.p75:,.2f}",
                f"- **Salary Disclosure Rate:** {c.disclosure_rate_pct}% ({c.disclosed_count} disclosed, {c.usable_disclosed_count} usable)",
            ]
        )
    else:
        lines.append(
            f"- **Salary Data:** Insufficient usable employer-disclosed records ({c.usable_disclosed_count} usable, {c.disclosure_rate_pct}% disclosure rate)."
        )
    if c.predicted_excluded_count > 0:
        lines.append(f"- **Provider-Predicted Salaries Excluded:** {c.predicted_excluded_count}")

    lines.extend(["", "## Top Requested Skills", ""])
    if brief.statistics.top_skills:
        lines.append("| Skill | Postings | % of Analyzed | Required | Preferred |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for sk in brief.statistics.top_skills:
            lines.append(
                f"| {sk.skill} | {sk.posting_count} | {sk.percentage}% | {sk.required_count} | {sk.preferred_count} |"
            )
    else:
        lines.append("No skills extracted from available postings.")

    lines.extend(["", "## Key Market Insights", ""])
    for ins in brief.insights:
        lines.append(
            f"### {ins.dimension.title()} (Confidence: {ins.confidence} | {ins.supporting_postings}/{ins.denominator} postings)"
        )
        lines.append(ins.finding)
        if ins.caveat:
            lines.append(f"- *Caveat:* {ins.caveat}")
        if ins.evidence:
            ev_str = ", ".join(
                f"[{e.posting_id}]({e.source_url})" if e.source_url else e.posting_id
                for e in ins.evidence
            )
            lines.append(f"- *Evidence:* {ev_str}")
        lines.append("")

    rec = brief.recommendations
    lines.extend(["## Recruiting Recommendations", ""])
    lines.append(f"- **Suggested Job Title:** {rec.suggested_job_title}")
    if rec.suggested_salary_min is not None and rec.suggested_salary_max is not None:
        lines.append(
            f"- **Suggested Salary Band:** {rec.salary_currency or c.target_currency} "
            f"{rec.suggested_salary_min:,.0f} – {rec.suggested_salary_max:,.0f} ({rec.salary_period or 'annual'})"
        )
    else:
        lines.append("- **Suggested Salary Band:** Not supported by available disclosed pay data")
    if rec.salary_rationale:
        lines.append(f"- **Salary Rationale:** {rec.salary_rationale}")
    if rec.top_skills_to_lead:
        lines.append(f"- **Lead Skills:** {', '.join(rec.top_skills_to_lead)}")
    for item in rec.recruiting_recommendations:
        lines.append(f"- {item}")

    rn = brief.run_notes
    lines.extend(
        [
            "",
            "## Run Notes & Methodology",
            "",
            f"- **Original Request:** {rn.original_request}",
            f"- **Data Source:** {rn.data_source}",
            f"- **Collection Timestamp:** {rn.collection_timestamp}",
            f"- **Postings Pipeline:** {rn.raw_postings_count} raw -> {rn.duplicate_postings_count} duplicates removed -> {rn.excluded_postings_count} irrelevant excluded -> {rn.unique_relevant_postings_count} unique relevant -> {rn.analyzed_postings_count} analyzed",
        ]
    )
    if rn.clarifications:
        lines.append("- **Clarifications (Questions & Answers):**")
        for item in rn.clarifications:
            q_text = "; ".join(item.questions) if item.questions else "None"
            a_text = "; ".join(item.answers) if item.answers else "None"
            lines.append(f"  - Round {item.round_number} — **Q:** {q_text} | **A:** {a_text}")
    else:
        lines.append("- **Clarifications:** None (request proceeded directly without pause)")
    if rn.failed_batches_count > 0:
        lines.append(f"- **Failed Analysis Batches:** {rn.failed_batches_count}")
    if rn.assumptions:
        lines.append(f"- **Assumptions:** {'; '.join(rn.assumptions)}")
    if rn.failures_and_warnings:
        lines.append(f"- **Warnings/Errors:** {'; '.join(rn.failures_and_warnings)}")
    if rn.data_quality_limitations:
        lines.append(f"- **Limitations:** {'; '.join(rn.data_quality_limitations)}")

    return "\n".join(lines).strip() + "\n"
