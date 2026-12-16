"""Paid real-model tests against Claude Haiku 5.5.

They are skipped unless both `AGENT_MIDDLEWARE_LIVE=1` and `ANTHROPIC_API_KEY` are set, and CI
sets neither. The README's "Development" section says how to run them and what they cost.
"""

from __future__ import annotations

from collections.abc import Mapping

LIVE_ENV = "AGENT_MIDDLEWARE_LIVE"
KEY_ENV = "ANTHROPIC_API_KEY"
SKIP_REASON = f"paid real-model test: set {LIVE_ENV}=1 and {KEY_ENV} to run it"


def live_enabled(environ: Mapping[str, str]) -> bool:
    """Return whether the paid tests may run: `AGENT_MIDDLEWARE_LIVE=1` and a non-empty key."""
    return environ.get(LIVE_ENV) == "1" and bool(environ.get(KEY_ENV))
