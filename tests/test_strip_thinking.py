"""Tests for the pure `strip_thinking` function."""

from __future__ import annotations

import copy
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from agent_middleware import strip_thinking

THINKING = {"type": "thinking", "thinking": "The user wants a refund.", "signature": "sig-a"}
REDACTED = {"type": "redacted_thinking", "data": "opaque-data"}
TEXT = {"type": "text", "text": "Let me transfer you."}
TOOL_USE: dict[str, Any] = {"type": "tool_use", "id": "call_1", "name": "transfer", "input": {}}


def _ai_with_thinking() -> AIMessage:
    return AIMessage(
        content=[THINKING, REDACTED, TEXT, TOOL_USE],
        id="ai-1",
        name="triage",
        tool_calls=[{"name": "transfer", "args": {}, "id": "call_1"}],
    )


def test_removes_thinking_and_redacted_thinking_blocks() -> None:
    [result] = strip_thinking([_ai_with_thinking()])

    assert isinstance(result, AIMessage)
    assert result.content == [TEXT, TOOL_USE]


def test_keeps_other_message_fields() -> None:
    [result] = strip_thinking([_ai_with_thinking()])

    assert isinstance(result, AIMessage)
    assert result.id == "ai-1"
    assert result.name == "triage"
    assert result.tool_calls == [
        {"name": "transfer", "args": {}, "id": "call_1", "type": "tool_call"}
    ]


def test_does_not_mutate_input() -> None:
    message = _ai_with_thinking()
    messages: list[AnyMessage] = [HumanMessage("refund please"), message]
    before = copy.deepcopy(messages)
    original_content = message.content

    result = strip_thinking(messages)

    assert messages == before
    assert message.content is original_content
    assert result[1] is not message
    assert result is not messages


def test_strips_every_ai_message() -> None:
    first = AIMessage(content=[THINKING, TEXT])
    second = AIMessage(content=[REDACTED, {"type": "text", "text": "Done."}])

    result = strip_thinking([first, HumanMessage("thanks"), second])

    assert [m.content for m in result] == [[TEXT], "thanks", [{"type": "text", "text": "Done."}]]


def test_leaves_messages_without_thinking_unchanged() -> None:
    string_ai = AIMessage(content="plain text")
    list_ai = AIMessage(content=[TEXT])
    messages: list[AnyMessage] = [
        HumanMessage("hi"),
        string_ai,
        list_ai,
        ToolMessage("ok", tool_call_id="call_1"),
    ]

    assert strip_thinking(messages) == messages


def test_only_changes_ai_messages() -> None:
    human = HumanMessage(content=[THINKING, TEXT])

    [result] = strip_thinking([human])

    assert result.content == [THINKING, TEXT]


def test_keeps_blocks_with_a_non_string_type() -> None:
    # A list is unhashable, so a set lookup on it would raise `TypeError`.
    odd: dict[str, Any] = {"type": ["thinking"], "data": "x"}
    message = AIMessage(content=[THINKING, odd, TEXT])

    [result] = strip_thinking([message])

    assert result.content == [odd, TEXT]


def test_removes_reasoning_blocks() -> None:
    reasoning = {"type": "reasoning", "reasoning": "Check the order.", "extras": {"signature": "s"}}
    message = AIMessage(content=[reasoning, TEXT])

    [result] = strip_thinking([message])

    assert result.content == [TEXT]


def test_removes_reasoning_blocks_with_odd_fields() -> None:
    # Only `type` is read, so fields of the wrong type cannot make it raise.
    odd: dict[str, Any] = {"type": "reasoning", "reasoning": 42, "extras": ["not", "a", "dict"]}
    message = AIMessage(content=[odd, TEXT])

    [result] = strip_thinking([message])

    assert result.content == [TEXT]


def test_empty_list() -> None:
    assert strip_thinking([]) == []
