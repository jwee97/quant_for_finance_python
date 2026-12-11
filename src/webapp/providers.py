"""Compatibility alias: the shared provider helpers (secrets, redaction, the rate limiter, the no-redirect GET) live in :mod:`src.utils.providers`.

They never depended on the web layer, and the market-data and fundamentals packages (which sit below it) import them, so keeping them here made lower layers import ``webapp`` (a violation found by
``scripts/check_architecture.py``). Existing imports ``from src.webapp.providers import ...`` keep working through this module.
"""

from __future__ import annotations

from ..utils.providers import MAX_BODY_BYTES, RateLimiter, RateLimitTimeout, read_secret, redact, tidy_key, urllib_transport  # noqa: F401

__all__ = ["MAX_BODY_BYTES", "RateLimiter", "RateLimitTimeout", "read_secret", "redact", "tidy_key", "urllib_transport"]
