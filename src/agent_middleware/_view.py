"""Build one agent's view of a message history shared by several agents."""

from __future__ import annotations

import inspect
import threading
import warnings
from collections.abc import Callable, Sequence
from typing import Literal, TypeAlias

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

Label: TypeAlias = Literal["bracket"] | Callable[[str, str], str]
"""How another agent's reply is labelled: `"bracket"` or a callable `(name, text) -> str`."""

UNNAMED_AGENT = "another agent"
"""Who an `AIMessage` with no `name` is attributed to. A callable label gets it as the name."""

_TEXT_BLOCK_TYPES = frozenset({"text", "thinking", "redacted_thinking", "reasoning"})
"""Content block types a reply may have and still count as text only for rule 3.

Thinking and reasoning blocks are not part of the label; any other block type (an image,
for example) makes the reply pass through unchanged.
"""

_warned_call_sites: set[tuple[str, int]] = set()
"""Call sites `(filename, lineno)` that have already had the unnamed-`AIMessage` warning."""
_warned_call_sites_lock = threading.Lock()


def _is_text_only(message: AIMessage) -> bool:
    content = message.content
    if isinstance(content, str):
        return True
    return all(
        isinstance(block, str) or block.get("type") in _TEXT_BLOCK_TYPES for block in content
    )


def _first_warning_at_call_site() -> bool:
    """Return whether `view_for`'s caller has not had the unnamed warning yet, and record it."""
    frame = inspect.currentframe()
    try:
        caller = frame.f_back.f_back if frame and frame.f_back else None
        if caller is None:
            return True
        call_site = (caller.f_code.co_filename, caller.f_lineno)
    finally:
        del frame
    with _warned_call_sites_lock:
        if call_site in _warned_call_sites:
            return False
        _warned_call_sites.add(call_site)
        return True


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
            if not _is_text_only(message):
                view.append(message)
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
       whose content is the label applied to its text. It keeps its `name` and `id`. Thinking
       and reasoning blocks count as text here but are left out of the label. With no name,
       the label says `another agent`, and a `UserWarning` is emitted at most once per call
       site of `view_for`, whatever the message ids.
    4. A `ToolMessage` answering a remembered call is dropped.
    5. Everything else passes through unchanged, including a reply from another agent with
       no tool calls whose content has any non-text block, such as an image.

    `label` is `"bracket"` (`[<name> agent]: <text>`) or a callable `(name, text) -> str`.
    The function is pure: it returns a new list and never mutates its input. It does not
    strip thinking blocks; use `strip_thinking` for that.
    """
    view, unnamed_ids = _build_view(agent_name, messages, label)
    if unnamed_ids and _first_warning_at_call_site():
        warnings.warn(_unnamed_warning_text(agent_name, unnamed_ids), UserWarning, stacklevel=2)
    return view
