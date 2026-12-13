"""Deterministic compensation normalization and percentile aggregation."""

from __future__ import annotations

import statistics

from app.schemas.job import JobPosting, PostingExtraction, SalaryPeriod
from app.schemas.market_brief import CompensationStats

HOURS_PER_FULL_TIME_YEAR = 2080
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linearly interpolated percentile matching standard inclusive quartile definition."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list")
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    low = int(pos)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = pos - low
    val = sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac
    return round(val, 2)


def _is_part_time_or_contract(employment_type: str | None) -> bool:
    if not employment_type:
        return False
    lowered = employment_type.lower()
    return any(
        tok in lowered for tok in ("part_time", "part-time", "contract", "temp", "freelance")
    )


def normalize_to_annual(
    *,
    salary_min: float | None,
    salary_max: float | None,
    currency: str | None,
    period: SalaryPeriod,
    target_currency: str,
    employment_type: str | None,
    fx_rates: dict[str, float],
) -> tuple[float | None, str | None]:
    """Normalize a posting's compensation to annual target currency."""
    if salary_min is None and salary_max is None:
        return None, None
    if salary_min is not None and salary_min <= 0:
        return None, "Non-positive salary_min"
    if salary_max is not None and salary_max <= 0:
        return None, "Non-positive salary_max"
    if salary_min is not None and salary_max is not None and salary_max < salary_min:
        return None, "Invalid salary range (salary_max < salary_min)"

    if salary_min is not None and salary_max is not None:
        representative = (salary_min + salary_max) / 2.0
    else:
        representative = float(salary_min if salary_min is not None else salary_max)  # type: ignore[arg-type]

    if period == "annual":
        annual = representative
    elif period == "monthly":
        annual = representative * MONTHS_PER_YEAR
    elif period == "weekly":
        annual = representative * WEEKS_PER_YEAR
    elif period == "hourly":
        if _is_part_time_or_contract(employment_type):
            return None, "Hourly part-time/contract pay excluded from full-time annual equivalent"
        annual = representative * HOURS_PER_FULL_TIME_YEAR
    else:
        return None, "Ambiguous or unknown salary period"

    src_currency = (currency or "").strip().upper()
    dst_currency = target_currency.strip().upper()
    if not src_currency:
        return None, "Missing salary currency"
    if src_currency != dst_currency:
        rate_key = f"{src_currency}_{dst_currency}"
        rate = fx_rates.get(rate_key)
        if rate is None or rate <= 0:
            return None, f"Incompatible currency {src_currency} (no FX rate for {rate_key})"
        annual *= rate

    return round(annual, 2), None


def compute_compensation_stats(
    postings: list[JobPosting],
    *,
    target_currency: str,
    extractions_by_id: dict[str, PostingExtraction] | None = None,
    fx_rates: dict[str, float] | None = None,
    fx_rates_as_of: str | None = None,
) -> CompensationStats:
    """Aggregate pooled employer-disclosed annual compensation stats."""
    rates = {k.upper(): v for k, v in (fx_rates or {}).items() if v > 0}
    disclosed_values: list[float] = []
    predicted_values: list[float] = []
    disclosed_count = 0
    predicted_excluded_count = 0
    excluded_incompatible_count = 0
    exclusion_reasons_set: set[str] = set()
    used_fx = False
    extractions = extractions_by_id or {}

    for posting in postings:
        ext = extractions.get(posting.posting_id)
        s_min, s_max = posting.salary_min, posting.salary_max
        s_curr, s_period = posting.salary_currency, posting.salary_period
        is_predicted = posting.salary_is_predicted

        if (
            s_min is None
            and s_max is None
            and ext is not None
            and (ext.explicit_salary_min is not None or ext.explicit_salary_max is not None)
        ):
            s_min, s_max = ext.explicit_salary_min, ext.explicit_salary_max
            s_curr = ext.explicit_salary_currency or target_currency
            s_period = ext.explicit_salary_period
            is_predicted = False

        if s_min is None and s_max is None:
            continue

        if is_predicted:
            predicted_excluded_count += 1
            pred_val, _ = normalize_to_annual(
                salary_min=s_min,
                salary_max=s_max,
                currency=s_curr,
                period=s_period,
                target_currency=target_currency,
                employment_type=posting.employment_type,
                fx_rates=rates,
            )
            if pred_val is not None:
                predicted_values.append(pred_val)
            continue

        disclosed_count += 1
        if (
            s_curr
            and s_curr.upper() != target_currency.upper()
            and f"{s_curr.upper()}_{target_currency.upper()}" in rates
        ):
            used_fx = True

        val, reason = normalize_to_annual(
            salary_min=s_min,
            salary_max=s_max,
            currency=s_curr,
            period=s_period,
            target_currency=target_currency,
            employment_type=posting.employment_type,
            fx_rates=rates,
        )
        if val is not None:
            disclosed_values.append(val)
        elif reason:
            excluded_incompatible_count += 1
            exclusion_reasons_set.add(reason)

    disclosed_values.sort()
    predicted_values.sort()
    total_relevant = len(postings)
    disclosure_rate_pct = (
        round((disclosed_count / total_relevant) * 100.0, 1) if total_relevant > 0 else 0.0
    )

    fx_prov = (
        f"Configured FX rates applied (as of {fx_rates_as_of or 'configured runtime'})"
        if used_fx
        else None
    )
    notes = [
        "Representative posting salary uses the midpoint when both salary_min and salary_max are present.",
        "Percentiles (P25, median, P75) are computed across pooled posting-level annual records.",
        f"Hourly full-time roles are annualized using {HOURS_PER_FULL_TIME_YEAR} hours/year; part-time and contract hourly roles are excluded.",
        "Provider-predicted salaries are excluded from employer-disclosed compensation statistics.",
    ]

    return CompensationStats(
        target_currency=target_currency.upper(),
        target_period="annual",
        median=round(statistics.median(disclosed_values), 2) if disclosed_values else None,
        p25=_percentile(disclosed_values, 25.0) if disclosed_values else None,
        p75=_percentile(disclosed_values, 75.0) if disclosed_values else None,
        disclosed_count=disclosed_count,
        disclosure_rate_pct=disclosure_rate_pct,
        usable_disclosed_count=len(disclosed_values),
        predicted_excluded_count=predicted_excluded_count,
        predicted_median=round(statistics.median(predicted_values), 2)
        if predicted_values
        else None,
        excluded_incompatible_count=excluded_incompatible_count,
        exclusion_reasons=sorted(exclusion_reasons_set),
        methodology_notes=notes,
        fx_provenance=fx_prov,
    )
