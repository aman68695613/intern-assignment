"""Standard Python logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.config import Settings


class SecretRedactingFilter(logging.Filter):
    """Mask configured secret values if they appear in log messages or args."""

    def __init__(self, secrets: list[str] | None = None) -> None:
        super().__init__()
        self._secrets = [s for s in (secrets or []) if s]

    def _redact(self, text: str) -> str:
        cleaned = text
        for secret in self._secrets:
            if secret in cleaned:
                cleaned = cleaned.replace(secret, "***")
        return cleaned

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if isinstance(record.args, dict):
            record.args = {
                k: self._redact(v) if isinstance(v, str) else v for k, v in record.args.items()
            }
        elif isinstance(record.args, tuple):
            record.args = tuple(self._redact(a) if isinstance(a, str) else a for a in record.args)
        return True


def _collect_secrets(settings: Settings | None) -> list[str]:
    if settings is None:
        return []
    secrets: list[str] = []
    for field in (
        settings.google_api_key,
        settings.adzuna_app_id,
        settings.adzuna_app_key,
        settings.langsmith_api_key,
    ):
        if field is not None and (val := field.get_secret_value().strip()):
            secrets.append(val)
    return secrets


def setup_logging(settings: Settings | None = None, *, level: str | None = None) -> logging.Logger:
    """Configure the 'app' package logger idempotently."""
    chosen_level_name = (level or (settings.log_level if settings else "INFO")).strip().upper()
    chosen_level = getattr(logging, chosen_level_name, logging.INFO)

    app_logger = logging.getLogger("app")
    app_logger.setLevel(chosen_level)

    for existing in list(app_logger.handlers):
        if getattr(existing, "_talentscout_handler", False):
            app_logger.removeHandler(existing)

    handler = logging.StreamHandler(sys.stdout)
    handler._talentscout_handler = True  # type: ignore[attr-defined]
    handler.setLevel(chosen_level)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    handler.addFilter(SecretRedactingFilter(_collect_secrets(settings)))
    app_logger.addHandler(handler)

    if chosen_level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
