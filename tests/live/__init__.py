"""Paid real-model tests against Claude Haiku 5.5.

They are skipped unless both `AGENT_MIDDLEWARE_LIVE=1` and `ANTHROPIC_API_KEY` are set, and
always skipped when `CI` is set to a true value, so a CI job that inherits both variables still
can't run them. The README's "Development" section says how to run them and what they cost.
"""

from __future__ import annotations

from collections.abc import Mapping

LIVE_ENV = "AGENT_MIDDLEWARE_LIVE"
KEY_ENV = "ANTHROPIC_API_KEY"
CI_ENV = "CI"
TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
SKIP_REASON = f"paid real-model test: set {LIVE_ENV}=1 and {KEY_ENV} to run it"
CI_SKIP_REASON = f"paid real-model test: live tests never run in CI ({CI_ENV} is set)"


def in_ci(environ: Mapping[str, str]) -> bool:
    """Return whether `CI` is set to a true value (`1`, `true`, `yes` or `on`, any case)."""
    return environ.get(CI_ENV, "").strip().lower() in TRUE_VALUES


def live_enabled(environ: Mapping[str, str]) -> bool:
    """Return whether the paid tests may run: not in CI, `AGENT_MIDDLEWARE_LIVE=1` and a key."""
    if in_ci(environ):
        return False
    return environ.get(LIVE_ENV) == "1" and bool(environ.get(KEY_ENV))


def skip_reason(environ: Mapping[str, str]) -> str:
    """Return why the paid tests are skipped in `environ`."""
    return CI_SKIP_REASON if in_ci(environ) else SKIP_REASON
