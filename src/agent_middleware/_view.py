"""Build one agent's view of a message history shared by several agents."""

from __future__ import annotations

import copy
import inspect
import threading
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeAlias, cast

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from agent_middleware._blocks import THINKING_BLOCK_TYPES

Label: TypeAlias = Literal["bracket"] | Callable[[str, str], str]
"""How another agent's reply is labelled: `"bracket"` or a callable `(name, text) -> str`."""

UNNAMED_AGENT = "another agent"
"""Who an `AIMessage` with no `name` is attributed to. A callable label gets it as the name."""

_warned_call_sites: set[tuple[str, int]] = set()
"""Call sites `(filename, lineno)` that have already had the unnamed-`AIMessage` warning."""
_warned_call_sites_lock = threading.Lock()


def _block_kind(block: object) -> Literal["text", "thinking", "other"]:
    """Classify one content block. Its fields are checked before use: content is untrusted.

    A text reply may have thinking blocks (`THINKING_BLOCK_TYPES`) besides text; they are left
    out of the label and kept. A reply needs at least one text block as well; thinking alone
    is not text. Any other block (an image, a block whose `type` is not a string, a text block
    whose `text` is not a string) makes the reply pass through unchanged.
    """
    if isinstance(block, str):
        return "text"
    if not isinstance(block, dict):
        return "other"
    fields = cast("dict[object, object]", block)
    block_type = fields.get("type")
    if not isinstance(block_type, str):
        return "other"
    if block_type == "text":
        return "text" if isinstance(fields.get("text"), str) else "other"
    if block_type in THINKING_BLOCK_TYPES:
        return "thinking"
    return "other"


def _is_text_reply(message: AIMessage) -> bool:
    """Return whether rule 3 applies: some text, and nothing but text and thinking blocks."""
    content = cast("object", message.content)
    if isinstance(content, str):
        return content != ""
    if not isinstance(content, list):
        return False
    kinds = [_block_kind(block) for block in cast("list[object]", content)]
    return "text" in kinds and "other" not in kinds


def _relabelled_content(message: AIMessage, labelled: str) -> str | list[str | dict[str, Any]]:
    """Return the content of a relabelled text reply, given its labelled text.

    Content with no thinking blocks becomes the labelled string. Otherwise the thinking blocks
    stay in place, as copies, and the text becomes one labelled `text` block at the position
    of the first text block.
    """
    content = cast("object", message.content)
    if not isinstance(content, list):
        return labelled
    blocks = cast("list[object]", content)
    if all(_block_kind(block) == "text" for block in blocks):
        return labelled
    result: list[str | dict[str, Any]] = []
    text_placed = False
    for block in blocks:
        if _block_kind(block) == "thinking":
            result.append(copy.deepcopy(cast("dict[str, Any]", block)))
        elif not text_placed:
            result.append({"type": "text", "text": labelled})
            text_placed = True
    return result


def _call_id(call: object) -> str | None:
    """Return a tool call's id if it is a string. The id is hashed, so it is checked first."""
    if not isinstance(call, dict):
        return None
    call_id = cast("dict[object, object]", call).get("id")
    return call_id if isinstance(call_id, str) else None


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


def resolve_label(label: Label) -> Callable[[str | None, str], str]:
    """Return the labelling function for `label`, or raise `ValueError` if it is invalid."""
    if label == "bracket":
        return _bracket
    if callable(label):
        custom = label
        return lambda name, text: custom(UNNAMED_AGENT if name is None else name, text)
    raise ValueError(f'label must be "bracket" or a callable (name, text) -> str, got {label!r}')


def build_view(
    agent_name: str, messages: Sequence[AnyMessage], label: Label
) -> tuple[list[AnyMessage], list[str | None]]:
    """Return the agent view and the ids of the unnamed `AIMessage`s that were relabelled.

    This is `view_for` without the warning, for callers that decide when to warn.
    """
    apply_label = resolve_label(label)
    dropped_call_ids: set[str] = set()
    unnamed_ids: list[str | None] = []
    view: list[AnyMessage] = []

    for message in messages:
        if isinstance(message, AIMessage):
            if message.name == agent_name:
                view.append(message)
                continue
            if message.tool_calls or message.invalid_tool_calls:
                for call in [*message.tool_calls, *message.invalid_tool_calls]:
                    call_id = _call_id(call)
                    if call_id is not None:
                        dropped_call_ids.add(call_id)
                continue
            if not _is_text_reply(message):
                view.append(message)
                continue
            if message.name is None:
                unnamed_ids.append(message.id)
            view.append(
                AIMessage(
                    content=_relabelled_content(
                        message, apply_label(message.name, str(message.text))
                    ),
                    name=message.name,
                    id=message.id,
                )
            )
            continue
        if isinstance(message, ToolMessage):
            tool_call_id = cast("object", message.tool_call_id)
            if isinstance(tool_call_id, str) and tool_call_id in dropped_call_ids:
                continue
        view.append(message)

    return view, unnamed_ids


def unnamed_warning_text(agent_name: str, message_ids: Sequence[str | None]) -> str:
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
    3. An `AIMessage` with another name or no name and text content becomes a new
       `AIMessage` whose content is the label applied to its text. It keeps its `name` and
       `id`. Text content means at least one piece of text (a non-empty string content, a
       string item, or a `text` block whose `text` is a string) and no blocks other than
       text, `thinking`, `redacted_thinking` and `reasoning`. Thinking and reasoning blocks
       are left out of the label. Without them, the new content is the labelled string.
       With them, they are kept unchanged and in order, and the text is replaced by one
       labelled `text` block at the position of the first text. With no name, the label
       says `another agent`, and a
       `UserWarning` is emitted at most once per call site of `view_for`, whatever the
       message ids.
    4. A `ToolMessage` answering a remembered call is dropped.
    5. Everything else passes through unchanged, including a reply from another agent with
       no tool calls that is not text content: one with an image or any other block, a block
       whose `type` is not a string, only thinking blocks, or empty content.

    `label` is `"bracket"` (`[<name> agent]: <text>`) or a callable `(name, text) -> str`.
    The function is pure: it returns a new list and never mutates its input. It does not
    strip thinking blocks; use `strip_thinking` for that.
    """
    view, unnamed_ids = build_view(agent_name, messages, label)
    if unnamed_ids and _first_warning_at_call_site():
        warnings.warn(unnamed_warning_text(agent_name, unnamed_ids), UserWarning, stacklevel=2)
    return view
