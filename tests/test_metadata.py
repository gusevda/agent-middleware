"""Checks on the installed package metadata that PyPI shows."""

from __future__ import annotations

from importlib.metadata import metadata

import pytest

REPO_URL = "https://github.com/gusevda/agent-middleware"
FIELDS = ("Version", "License-Expression", "Author", "Author-email", "Keywords", "Project-URL")


@pytest.fixture
def meta() -> dict[str, list[str]]:
    message = metadata("agent-middleware")
    return {key: [str(value) for value in message.get_all(key) or []] for key in FIELDS}


def test_first_version_is_0_1_0(meta: dict[str, list[str]]) -> None:
    assert meta["Version"] == ["0.1.0"]


def test_license_is_mit(meta: dict[str, list[str]]) -> None:
    assert meta["License-Expression"] == ["MIT"]


def test_author_is_dmitry_gusev(meta: dict[str, list[str]]) -> None:
    authors = meta["Author"] + meta["Author-email"]
    assert any("Dmitry Gusev" in author for author in authors)


def test_keywords(meta: dict[str, list[str]]) -> None:
    keywords = {k.strip() for line in meta["Keywords"] for k in line.split(",")}
    assert {"langchain", "langgraph", "middleware", "anthropic"} <= keywords


def test_repository_url(meta: dict[str, list[str]]) -> None:
    assert any(url.endswith(REPO_URL) for url in meta["Project-URL"])
