"""
Structured logging for Agri Doctor.

All log handlers write to stderr only (never to files that could be served).
Credentials are NEVER logged — this module enforces that via a sanitising filter.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import Optional


# Patterns that look like API keys / secrets
_SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_\-]?key|password|secret|token|bearer)\s*[=:]\s*\S+"),
    re.compile(r"[A-Za-z0-9_\-]{32,}"),  # long opaque strings
]

_SAFE_PLACEHOLDER = "[REDACTED]"


class CredentialSanitiserFilter(logging.Filter):
    """Strip credential-like strings from log records before emission."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.msg = _sanitise(str(record.msg))
        record.args = tuple(
            _sanitise(str(a)) if isinstance(a, str) else a
            for a in (record.args or ())
        )
        return True


def _sanitise(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_SAFE_PLACEHOLDER, text)
    return text


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """
    Return a logger with the credential-sanitising filter attached.

    Usage:
        from utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Agent started")
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(CredentialSanitiserFilter())
        logger.addHandler(handler)
        logger.propagate = False

    if level is not None:
        logger.setLevel(level)
    elif logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)

    return logger


# Module-level root logger for quick imports
logger = get_logger("agri_doctor")
