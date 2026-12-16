"""The paid tests in `tests/live/` are skipped unless they are switched on.

These tests are free. They run pytest on `tests/live/` in a subprocess with the switch off in
each way it can be off, and check that every live test is collected and skipped. Without the
skip guard the live tests would run and fail, so these tests would fail too. One way it is off
is `CI=true` with both live variables set: live tests never run in CI.

The subprocess gets no real key, and its Anthropic base URL points at a closed local port, so
even a broken guard can't send a request to the API. It doesn't inherit `CI`; a case that
needs it sets it.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.live import CI_ENV, CI_SKIP_REASON, KEY_ENV, LIVE_ENV, SKIP_REASON, live_enabled

ROOT = Path(__file__).resolve().parent.parent
LIVE_DIR = ROOT / "tests" / "live"
CLOSED_PORT_URL = "http://127.0.0.1:9"
DROPPED_PREFIXES = ("ANTHROPIC_", "AGENT_MIDDLEWARE_", "LANGSMITH_", "LANGCHAIN_")


@pytest.mark.parametrize(
    ("environ", "enabled"),
    [
        ({}, False),
        ({LIVE_ENV: "1"}, False),
        ({KEY_ENV: "not-a-real-key"}, False),
        ({LIVE_ENV: "1", KEY_ENV: ""}, False),
        ({LIVE_ENV: "0", KEY_ENV: "not-a-real-key"}, False),
        ({LIVE_ENV: "true", KEY_ENV: "not-a-real-key"}, False),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key"}, True),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key", CI_ENV: "true"}, False),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key", CI_ENV: "TRUE"}, False),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key", CI_ENV: "1"}, False),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key", CI_ENV: "false"}, True),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key", CI_ENV: ""}, True),
    ],
)
def test_live_enabled_needs_both_variables(environ: dict[str, str], enabled: bool) -> None:
    assert live_enabled(environ) is enabled


def _pytest(extra_env: dict[str, str], *args: str) -> str:
    """Run pytest on `tests/live/` in a subprocess that can't reach the API, return its output."""
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(DROPPED_PREFIXES) and k != CI_ENV
    }
    env.update(
        {
            "ANTHROPIC_API_URL": CLOSED_PORT_URL,
            "ANTHROPIC_BASE_URL": CLOSED_PORT_URL,
            **extra_env,
        }
    )
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(LIVE_DIR), "-p", "no:cacheprovider", "-q", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    return output


@functools.cache
def _collected() -> int:
    output = _pytest({}, "--collect-only")
    return len([line for line in output.splitlines() if "::" in line])


@pytest.mark.parametrize(
    ("extra_env", "reason"),
    [
        ({}, SKIP_REASON),
        ({LIVE_ENV: "1"}, SKIP_REASON),
        ({KEY_ENV: "not-a-real-key"}, SKIP_REASON),
        ({LIVE_ENV: "0", KEY_ENV: "not-a-real-key"}, SKIP_REASON),
        ({LIVE_ENV: "1", KEY_ENV: "not-a-real-key", CI_ENV: "true"}, CI_SKIP_REASON),
    ],
    ids=["neither", "live-only", "key-only", "live-0-with-key", "both-in-ci"],
)
def test_live_tests_are_collected_and_skipped(extra_env: dict[str, str], reason: str) -> None:
    collected = _collected()
    assert collected >= 6

    output = _pytest(extra_env, "-rs")

    summary = output.strip().splitlines()[-1]
    assert re.fullmatch(rf"{collected} skipped in [\d.]+s", summary), output
    assert output.count(reason) >= 1, output
