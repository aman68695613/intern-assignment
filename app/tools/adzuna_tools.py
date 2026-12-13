"""Adzuna Jobs API client and LangChain @tool integration."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx
from langchain.tools import tool

from app.config import (
    COUNTRY_DEFAULT_CURRENCY,
    SUPPORTED_ADZUNA_COUNTRIES,
    Settings,
    get_settings,
)
from app.logging_config import get_logger
from app.schemas.hiring import SearchAttemptRecord
from app.schemas.job import JobPosting, SalaryPeriod

logger = get_logger(__name__)

ALLOWED_ADZUNA_FILTERS: frozenset[str] = frozenset(
    {"full_time", "part_time", "permanent", "contract", "salary_min", "sort_by"}
)
ALLOWED_HOSTS: frozenset[str] = frozenset({"api.adzuna.com"})


class AdzunaAuthError(RuntimeError):
    """Permanent authentication failure (HTTP 401/403 or missing credentials)."""


class AdzunaRequestError(ValueError):
    """Permanent invalid request parameters or URL validation error."""


def _validate_base_url(base_url: str, *, allow_custom_host_for_tests: bool = False) -> str:
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("https", "http"):
        raise AdzunaRequestError("Adzuna base URL must use http or https.")
    if not allow_custom_host_for_tests and (
        parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS
    ):
        raise AdzunaRequestError(
            f"Disallowed Adzuna host '{parsed.hostname}'. Allowed: {sorted(ALLOWED_HOSTS)}"
        )
    return base_url.rstrip("/")


def _redact_secrets(text: str, settings: Settings) -> str:
    cleaned = text
    for secret in (settings.adzuna_app_id, settings.adzuna_app_key, settings.google_api_key):
        if secret:
            val = secret.get_secret_value()
            if val:
                cleaned = cleaned.replace(val, "***")
    return cleaned


def _infer_salary_period(
    salary_min: float | None,
    salary_max: float | None,
    description: str,
) -> SalaryPeriod:
    values = [v for v in (salary_min, salary_max) if v is not None and v > 0]
    if not values:
        return "unknown"
    max_val = max(values)
    desc_lower = description.lower()
    if max_val <= 250:
        return "hourly"
    if 250 < max_val <= 2500 and ("week" in desc_lower or "/wk" in desc_lower):
        return "weekly"
    return "annual"


def normalize_adzuna_result(
    raw: dict[str, Any],
    *,
    country: str,
    collected_at: str,
    query_tag: str | None = None,
) -> JobPosting | None:
    """Convert one raw Adzuna API result dict into a normalized JobPosting."""
    raw_id = str(raw.get("id") or "").strip()
    title = str(raw.get("title") or "").strip()
    if not title:
        return None
    if not raw_id:
        fallback_key = f"{title}|{raw.get('redirect_url', '')}|{raw.get('created', '')}"
        raw_id = hashlib.sha256(fallback_key.encode("utf-8")).hexdigest()[:16]

    company_obj = raw.get("company") if isinstance(raw.get("company"), dict) else {}
    location_obj = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    employer = str(company_obj.get("display_name") or "Unknown").strip() or "Unknown"
    location = str(location_obj.get("display_name") or "Unspecified").strip() or "Unspecified"
    description = str(raw.get("description") or "").strip()

    s_min_raw = raw.get("salary_min")
    s_max_raw = raw.get("salary_max")
    salary_min = float(s_min_raw) if isinstance(s_min_raw, (int, float)) else None
    salary_max = float(s_max_raw) if isinstance(s_max_raw, (int, float)) else None

    pred_raw = raw.get("salary_is_predicted")
    salary_is_predicted = str(pred_raw).strip().lower() in {"1", "true", "yes"}

    employment_parts = [str(p) for p in (raw.get("contract_time"), raw.get("contract_type")) if p]
    employment_type = "_".join(employment_parts) if employment_parts else None

    currency = COUNTRY_DEFAULT_CURRENCY.get(country.lower(), "USD")
    period = _infer_salary_period(salary_min, salary_max, description)

    return JobPosting(
        posting_id=f"adzuna:{country.lower()}:{raw_id}",
        title=title,
        employer=employer,
        location=location,
        country=country.lower(),
        description=description,
        posting_date=str(raw.get("created")) if raw.get("created") else None,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency if (salary_min is not None or salary_max is not None) else None,
        salary_period=period,
        salary_is_predicted=salary_is_predicted,
        employment_type=employment_type,
        source_url=str(raw.get("redirect_url")) if raw.get("redirect_url") else None,
        source_provider="adzuna",
        collected_at=collected_at,
        query_tag=query_tag,
    )


class AdzunaClient:
    """Bounded, credential-safe HTTP client for the Adzuna Jobs Search API."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.Client | None = None,
        allow_custom_host_for_tests: bool = False,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.base_url = _validate_base_url(
            self.settings.adzuna_base_url,
            allow_custom_host_for_tests=allow_custom_host_for_tests,
        )
        self._external_client = http_client
        self._sleep = sleep_fn

    def _get_credentials(self) -> tuple[str, str]:
        app_id = (
            self.settings.adzuna_app_id.get_secret_value() if self.settings.adzuna_app_id else ""
        )
        app_key = (
            self.settings.adzuna_app_key.get_secret_value() if self.settings.adzuna_app_key else ""
        )
        if not app_id.strip() or not app_key.strip():
            raise AdzunaAuthError(
                "ADZUNA_APP_ID and ADZUNA_APP_KEY must be configured to query Adzuna."
            )
        return app_id.strip(), app_key.strip()

    def search_jobs(
        self,
        *,
        title: str,
        location: str,
        country: str,
        page: int = 1,
        max_days_old: int = 30,
        filters: dict[str, Any] | None = None,
        attempt_number: int = 1,
        broadening_reason: str | None = None,
    ) -> tuple[list[JobPosting], SearchAttemptRecord]:
        """Execute one Adzuna job search request with bounded transport retries."""
        clean_title = title.strip()
        clean_location = location.strip()
        clean_country = country.strip().lower()
        if not clean_title:
            raise AdzunaRequestError("Search title must not be empty.")
        if clean_country not in SUPPORTED_ADZUNA_COUNTRIES:
            raise AdzunaRequestError(f"Unsupported Adzuna country code: '{clean_country}'.")
        if not (1 <= page <= 20):
            raise AdzunaRequestError(f"Page must be between 1 and 20, got {page}.")
        if not (1 <= max_days_old <= 365):
            raise AdzunaRequestError(f"max_days_old must be between 1 and 365, got {max_days_old}.")

        app_id, app_key = self._get_credentials()
        params: dict[str, Any] = {
            "app_id": app_id,
            "app_key": app_key,
            "what": clean_title,
            "results_per_page": self.settings.adzuna_results_per_page,
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if clean_location and clean_location.lower() not in {"remote", "anywhere", "all"}:
            params["where"] = clean_location
        elif clean_location.lower() == "remote":
            params["what"] = f"{clean_title} remote"

        for k, v in (filters or {}).items():
            if k in ALLOWED_ADZUNA_FILTERS and v is not None:
                params[k] = v

        url = f"{self.base_url}/jobs/{clean_country}/search/{page}"
        timestamp = datetime.now(UTC).isoformat()
        max_transport_retries = 2

        logger.info(
            "Adzuna search request: country=%s page=%d title=%r location=%r max_days_old=%d",
            clean_country,
            page,
            clean_title,
            clean_location,
            max_days_old,
        )

        def _error_attempt(msg: str) -> tuple[list[JobPosting], SearchAttemptRecord]:
            return [], SearchAttemptRecord(
                attempt_number=attempt_number,
                query_title=clean_title,
                location=clean_location,
                country_code=clean_country,
                page=page,
                max_days_old=max_days_old,
                status="error",
                error_message=msg,
                broadening_reason=broadening_reason,
                timestamp=timestamp,
            )

        last_error: str | None = None
        for retry_idx in range(max_transport_retries + 1):
            try:
                if self._external_client is not None:
                    response = self._external_client.get(
                        url,
                        params=params,
                        timeout=self.settings.adzuna_timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self.settings.adzuna_timeout_seconds) as client:
                        response = client.get(url, params=params)
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_error = _redact_secrets(f"Network/timeout error: {exc}", self.settings)
                logger.warning(
                    "Adzuna transport error (attempt %d/%d): %s",
                    retry_idx + 1,
                    max_transport_retries + 1,
                    last_error,
                )
                if retry_idx < max_transport_retries:
                    self._sleep(min(2.0**retry_idx, 4.0))
                    continue
                return _error_attempt(last_error)

            if response.status_code in (401, 403):
                logger.error("Adzuna authentication failed with HTTP %d", response.status_code)
                raise AdzunaAuthError(
                    f"Adzuna authentication failed with HTTP {response.status_code}."
                )

            if response.status_code in (400, 404):
                last_error = f"Adzuna rejected query parameters (HTTP {response.status_code})."
                logger.warning(last_error)
                return _error_attempt(last_error)

            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"Adzuna transient error (HTTP {response.status_code})."
                logger.warning(
                    "%s (attempt %d/%d)",
                    last_error,
                    retry_idx + 1,
                    max_transport_retries + 1,
                )
                if retry_idx < max_transport_retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else min(2.0**retry_idx, 4.0)
                    )
                    self._sleep(min(delay, 5.0))
                    continue
                return _error_attempt(last_error)

            if response.status_code >= 400:
                return _error_attempt(f"Adzuna returned unexpected HTTP {response.status_code}.")

            try:
                payload = response.json()
            except ValueError:
                return _error_attempt("Malformed JSON received from Adzuna API.")

            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                return _error_attempt("Malformed response schema from Adzuna API.")

            api_count = payload.get("count")
            reported_count = int(api_count) if isinstance(api_count, int) else None
            postings: list[JobPosting] = []
            for item in payload["results"]:
                if isinstance(item, dict):
                    normalized = normalize_adzuna_result(
                        item,
                        country=clean_country,
                        collected_at=timestamp,
                        query_tag=clean_title,
                    )
                    if normalized is not None:
                        postings.append(normalized)

            logger.info(
                "Adzuna search success: country=%s page=%d fetched=%d api_count=%s",
                clean_country,
                page,
                len(postings),
                reported_count,
            )
            return postings, SearchAttemptRecord(
                attempt_number=attempt_number,
                query_title=clean_title,
                location=clean_location,
                country_code=clean_country,
                page=page,
                max_days_old=max_days_old,
                api_reported_count=reported_count,
                fetched_count=len(postings),
                new_unique_count=len(postings),
                status="ok",
                broadening_reason=broadening_reason,
                timestamp=timestamp,
            )

        return _error_attempt(last_error or "Unknown Adzuna API error.")


def build_search_jobs_tool(
    client: AdzunaClient,
    *,
    default_filters: dict[str, Any] | None = None,
):
    """Build a LangChain @tool bound to an AdzunaClient instance."""

    @tool(response_format="content_and_artifact")
    def search_jobs(
        title: str,
        location: str,
        country: str,
        page: int = 1,
        max_days_old: int = 30,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Search real job advertisements using the configured Adzuna Jobs API."""
        try:
            postings, attempt = client.search_jobs(
                title=title,
                location=location,
                country=country,
                page=page,
                max_days_old=max_days_old,
                filters=default_filters,
            )
        except (AdzunaAuthError, AdzunaRequestError) as exc:
            error_msg = _redact_secrets(str(exc), client.settings)
            attempt = SearchAttemptRecord(
                attempt_number=1,
                query_title=title.strip() or "(empty)",
                location=location.strip(),
                country_code=country.strip().lower(),
                page=max(1, min(page, 20)),
                max_days_old=max(1, min(max_days_old, 365)),
                status="error",
                error_message=error_msg,
                timestamp=datetime.now(UTC).isoformat(),
            )
            summary = {
                "status": "error",
                "error": error_msg,
                "fetched_count": 0,
                "fatal_auth_error": isinstance(exc, AdzunaAuthError),
            }
            artifact = {
                "postings": [],
                "attempt": attempt.model_dump(),
                "fatal_auth_error": isinstance(exc, AdzunaAuthError),
            }
            return summary, artifact

        summary = {
            "status": attempt.status,
            "query_title": attempt.query_title,
            "location": attempt.location,
            "country_code": attempt.country_code,
            "page": attempt.page,
            "api_reported_count": attempt.api_reported_count,
            "fetched_count": len(postings),
            "sample_titles": [p.title for p in postings[:5]],
            "error": attempt.error_message,
        }
        artifact = {
            "postings": [p.model_dump() for p in postings],
            "attempt": attempt.model_dump(),
            "fatal_auth_error": False,
        }
        return summary, artifact

    return search_jobs
