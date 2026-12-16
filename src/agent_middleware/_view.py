"""Build one agent's view of a message history shared by several agents."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Literal, TypeAlias

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

Label: TypeAlias = Literal["bracket"] | Callable[[str, str], str]
"""How another agent's reply is labelled: `"bracket"` or a callable `(name, text) -> str`."""

UNNAMED_AGENT = "another agent"
"""Who an `AIMessage` with no `name` is attributed to. A callable label gets it as the name."""


def _bracket(name: str | None, text: str) -> str:
    who = UNNAMED_AGENT if name is None else f"{name} agent"
    return f"[{who}]: {text}"


def _resolve_label(label: Label) -> Callable[[str | None, str], str]:
    if label == "bracket":
        return _bracket
    if callable(label):
        custom = label
        return lambda name, text: custom(UNNAMED_AGENT if name is None else name, text)
    raise ValueError(f'label must be "bracket" or a callable (name, text) -> str, got {label!r}')


def _build_view(
    agent_name: str, messages: Sequence[AnyMessage], label: Label
) -> tuple[list[AnyMessage], list[str | None]]:
    """Return the agent view and the ids of the unnamed `AIMessage`s that were relabelled."""
    apply_label = _resolve_label(label)
    dropped_call_ids: set[str] = set()
    unnamed_ids: list[str | None] = []
    view: list[AnyMessage] = []

    for message in messages:
        if isinstance(message, AIMessage):
            if message.name == agent_name:
                view.append(message)
                continue
            if message.tool_calls or message.invalid_tool_calls:
                for call in message.tool_calls:
                    if call["id"] is not None:
                        dropped_call_ids.add(call["id"])
                for call in message.invalid_tool_calls:
                    if call["id"] is not None:
                        dropped_call_ids.add(call["id"])
                continue
            if message.name is None:
                unnamed_ids.append(message.id)
            view.append(
                AIMessage(
                    content=apply_label(message.name, str(message.text)),
                    name=message.name,
                    id=message.id,
                )
            )
            continue
        if isinstance(message, ToolMessage) and message.tool_call_id in dropped_call_ids:
            continue
        view.append(message)

    return view, unnamed_ids


def _unnamed_warning_text(agent_name: str, message_ids: Sequence[str | None]) -> str:
    """Return the warning text for unnamed `AIMessage`s. It never includes message content."""
    ids = ", ".join(repr(message_id) for message_id in message_ids)
    return (
        f"Agent view for {agent_name!r}: AIMessage(s) with no name (id {ids}) were labelled as "
        f"{UNNAMED_AGENT!r}. Give every agent a name, for example create_agent(name=...)."
    )


def view_for(
    agent_name: str, messages: Sequence[AnyMessage], *, label: Label = "bracket"
) -> list[AnyMessage]:
    """Return the agent view of a shared message history for the agent named `agent_name`.

    Attribution comes from `AIMessage.name`. Rules, in order:

    1. An `AIMessage` named `agent_name` stays unchanged.
    2. An `AIMessage` with another name or no name and any tool calls is dropped, text
       included, and its tool-call ids are remembered.
    3. An `AIMessage` with another name or no name and only text becomes a new `AIMessage`
       whose content is the label applied to its text. It keeps its `name` and `id`. With no
       name, the label says `another agent`, and one `UserWarning` is emitted per call.
    4. A `ToolMessage` answering a remembered call is dropped.
    5. Everything else passes through unchanged.

    `label` is `"bracket"` (`[<name> agent]: <text>`) or a callable `(name, text) -> str`.
    The function is pure: it returns a new list and never mutates its input. It does not
    strip thinking blocks; use `strip_thinking` for that.
    """
    view, unnamed_ids = _build_view(agent_name, messages, label)
    if unnamed_ids:
        warnings.warn(_unnamed_warning_text(agent_name, unnamed_ids), UserWarning, stacklevel=2)
    return view
