"""Skip every test in this directory unless the paid tests are switched on.

The skip is added at collection time, before any fixture runs, so no fixture of a skipped
test can reach the API.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.live import live_enabled, skip_reason

LIVE_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if live_enabled(os.environ):
        return
    skip = pytest.mark.skip(reason=skip_reason(os.environ))
    for item in items:
        if LIVE_DIR in item.path.resolve().parents:
            item.add_marker(skip)
