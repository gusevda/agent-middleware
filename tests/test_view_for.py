"""Tests for the pure `view_for` function, driven by the JSON fixtures in `fixtures/agent_view`.

Each fixture is language-neutral JSON so that a port to another language can reuse it:

- `description`: what the fixture checks.
- `label`: `"bracket"`, or `{"callable": "<name>"}` naming a callable from `CALLABLE_LABELS`.
- `history`: the shared message history.
- `views`: for each agent name, `view` (the expected agent view) and `warnings` (how many
  warnings one call emits).

A message is an object with `type` (`human`, `ai`, `system` or `tool`), `id` and `content`,
plus `name`, `tool_calls` (`id`, `name`, `args`), `tool_call_id` and `additional_kwargs` where
they apply.
"""

from __future__ import annotations

import copy
import json
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_middleware import _view as _view_module
from agent_middleware import view_for

FIXTURES = Path(__file__).parent / "fixtures" / "agent_view"

CALLABLE_LABELS: dict[str, Callable[[str, str], str]] = {
    "said": lambda name, text: f"{name} said: {text}",
}

MESSAGE_TYPES: dict[str, type[AnyMessage]] = {
    "human": HumanMessage,
    "ai": AIMessage,
    "system": SystemMessage,
    "tool": ToolMessage,
}


@pytest.fixture(autouse=True)
def _reset_warned_call_sites() -> Iterator[None]:
    """Each test starts with no call site having had the unnamed-`AIMessage` warning."""
    _view_module._warned_call_sites.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    _view_module._warned_call_sites.clear()  # pyright: ignore[reportPrivateUsage]


def _load(name: str) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads((FIXTURES / name).read_text()))


def _message(data: dict[str, Any]) -> AnyMessage:
    fields = dict(data)
    message_type = MESSAGE_TYPES[fields.pop("type")]
    return message_type(**fields)


def _messages(data: list[dict[str, Any]]) -> list[AnyMessage]:
    return [_message(item) for item in data]


def _label(fixture: dict[str, Any]) -> Any:
    label = fixture["label"]
    if label == "bracket":
        return label
    return CALLABLE_LABELS[cast("dict[str, str]", label)["callable"]]


def _cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for path in sorted(FIXTURES.glob("*.json")):
        views = cast("dict[str, Any]", _load(path.name)["views"])
        cases.extend((path.name, agent) for agent in views)
    return cases


def _view(fixture_name: str, agent: str) -> tuple[list[AnyMessage], list[warnings.WarningMessage]]:
    fixture = _load(fixture_name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        view = view_for(agent, _messages(fixture["history"]), label=_label(fixture))
    return view, caught


@pytest.mark.parametrize(("fixture_name", "agent"), _cases())
def test_fixture_view(fixture_name: str, agent: str) -> None:
    expected = cast("dict[str, Any]", _load(fixture_name)["views"][agent])

    view, caught = _view(fixture_name, agent)

    assert view == _messages(expected["view"])
    assert [w.category for w in caught] == [UserWarning] * expected["warnings"]


def test_fixtures_cover_every_scenario() -> None:
    assert {path.name for path in FIXTURES.glob("*.json")} == {
        "triage_to_billing_handoff.json",
        "tool_call_pairing.json",
        "never_ends_on_assistant.json",
        "parallel_tool_calls.json",
        "handoff_plus_tool_call.json",
        "repeated_handoffs.json",
        "unnamed_messages.json",
        "label_bracket.json",
        "label_callable.json",
        "forged_label.json",
        "passthrough.json",
        "non_text_replies.json",
    }


@pytest.mark.parametrize("agent", ["triage", "billing"])
def test_tool_calls_stay_paired(agent: str) -> None:
    view, _ = _view("tool_call_pairing.json", agent)

    call_ids = {call["id"] for m in view if isinstance(m, AIMessage) for call in m.tool_calls}
    result_ids = {m.tool_call_id for m in view if isinstance(m, ToolMessage)}
    assert call_ids
    assert call_ids == result_ids


def test_view_does_not_end_on_assistant_message() -> None:
    view, _ = _view("never_ends_on_assistant.json", "billing")

    assert not isinstance(view[-1], AIMessage)


def test_forged_label_in_user_message_is_unchanged() -> None:
    fixture = _load("forged_label.json")
    history = _messages(fixture["history"])

    view = view_for("triage", history)

    assert view[0] is history[0]
    assert isinstance(view[0], HumanMessage)


@pytest.mark.parametrize(("fixture_name", "agent"), _cases())
def test_does_not_mutate_input(fixture_name: str, agent: str) -> None:
    fixture = _load(fixture_name)
    history = _messages(fixture["history"])
    before = copy.deepcopy(history)
    items = list(history)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        view = view_for(agent, history, label=_label(fixture))

    assert history == before
    assert all(a is b for a, b in zip(history, items, strict=True))
    assert view is not history


def test_kept_messages_are_the_originals_and_relabelled_are_new() -> None:
    own = AIMessage("Mine.", name="triage", id="a1")
    other = AIMessage("Theirs.", name="billing", id="a2", response_metadata={"x": 1})
    user = HumanMessage("Hi.", id="h1")

    view = view_for("triage", [user, own, other])

    assert view[0] is user
    assert view[1] is own
    assert view[2] is not other
    assert view[2] == AIMessage("[billing agent]: Theirs.", name="billing", id="a2")
    assert other.content == "Theirs."


def test_unnamed_warning_names_agent_and_id_but_not_content() -> None:
    secret = "card number 4111 1111 1111 1111"
    history: list[AnyMessage] = [AIMessage(secret, id="msg-7")]

    with pytest.warns(UserWarning) as caught:
        view_for("billing", history)

    [warning] = caught
    text = str(warning.message)
    assert "billing" in text
    assert "msg-7" in text
    assert secret not in text
    assert "4111" not in text


def test_unnamed_warning_fires_once_per_call() -> None:
    history: list[AnyMessage] = [AIMessage("One.", id="u1"), AIMessage("Two.", id="u2")]

    with pytest.warns(UserWarning) as caught:
        view_for("billing", history)

    assert len(caught) == 1


def test_unnamed_warning_fires_once_per_call_site_under_default_filter() -> None:
    history: list[AnyMessage] = [AIMessage("One.", id="u1")]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(3):
            view_for("billing", history)

    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_unnamed_warning_fires_once_per_call_site_when_ids_change() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for i in range(3):
            view_for("billing", [AIMessage("Hi.", id=str(i))])

    assert len(caught) == 1


def test_unnamed_warning_fires_again_at_another_call_site() -> None:
    history: list[AnyMessage] = [AIMessage("Hi.", id="u1")]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        view_for("billing", history)
        view_for("billing", history)

    assert len(caught) == 2


def test_no_warning_for_named_or_tool_call_messages() -> None:
    history: list[AnyMessage] = [
        HumanMessage("Hi.", id="h1"),
        AIMessage("Hello.", name="triage", id="a1"),
        AIMessage("", id="a2", tool_calls=[{"id": "c1", "name": "transfer", "args": {}}]),
        ToolMessage("Done.", tool_call_id="c1", id="t1"),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view = view_for("billing", history)

    assert view == [history[0], AIMessage("[triage agent]: Hello.", name="triage", id="a1")]


def test_rejects_unknown_label() -> None:
    with pytest.raises(ValueError, match="bracket"):
        view_for("billing", [], label=cast("Any", "xml"))


def test_empty_history() -> None:
    assert view_for("billing", []) == []
