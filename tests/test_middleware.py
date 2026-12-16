"""Unit tests for `StripThinkingMiddleware` hooks, called directly."""

from __future__ import annotations

import copy
from typing import Any, cast

import pytest
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.errors import ParentCommand
from langgraph.types import Command

from agent_middleware import StripThinkingMiddleware
from tests.fakes import RecordingFakeModel

THINKING = {"type": "thinking", "thinking": "Hand off to billing.", "signature": "sig-a"}
TEXT = {"type": "text", "text": "Transferring you."}


def _request() -> tuple[ModelRequest, dict[str, Any]]:
    """Return a request and the state dict it carries."""
    messages: list[AnyMessage] = [
        HumanMessage("refund please"),
        AIMessage(content=[THINKING, TEXT]),
        HumanMessage("thanks"),
    ]
    state: dict[str, Any] = {"messages": list(messages)}
    request = ModelRequest(
        model=RecordingFakeModel(messages=iter([])),
        messages=messages,
        state=cast("AgentState[Any]", state),
    )
    return request, state


def _assert_no_thinking(messages: list[AnyMessage]) -> None:
    for message in messages:
        if isinstance(message.content, list):
            assert THINKING not in message.content


def test_is_agent_middleware_with_both_hooks() -> None:
    assert isinstance(StripThinkingMiddleware(), AgentMiddleware)
    assert "wrap_model_call" in vars(StripThinkingMiddleware)
    assert "awrap_model_call" in vars(StripThinkingMiddleware)


def test_sync_hook_strips_and_returns_handler_result_untouched() -> None:
    request, state = _request()
    state_before = copy.deepcopy(state)
    response = ModelResponse(result=[AIMessage("ok")])
    seen: list[ModelRequest] = []

    def handler(req: ModelRequest) -> ModelResponse:
        seen.append(req)
        return response

    result = StripThinkingMiddleware().wrap_model_call(request, handler)

    assert result is response
    [passed] = seen
    _assert_no_thinking(passed.messages)
    assert passed.messages[1].content == [TEXT]
    assert request.messages[1].content == [THINKING, TEXT]
    assert state == state_before


@pytest.mark.asyncio
async def test_async_hook_strips_and_returns_handler_result_untouched() -> None:
    request, state = _request()
    state_before = copy.deepcopy(state)
    response = ModelResponse(result=[AIMessage("ok")])
    seen: list[ModelRequest] = []

    async def handler(req: ModelRequest) -> ModelResponse:
        seen.append(req)
        return response

    result = await StripThinkingMiddleware().awrap_model_call(request, handler)

    assert result is response
    [passed] = seen
    _assert_no_thinking(passed.messages)
    assert passed.messages[1].content == [TEXT]
    assert request.messages[1].content == [THINKING, TEXT]
    assert state == state_before


def test_sync_hook_does_not_catch_handler_exceptions() -> None:
    request, _ = _request()
    error = ParentCommand(Command(graph=Command.PARENT, goto="billing"))

    def handler(req: ModelRequest) -> ModelResponse:
        raise error

    with pytest.raises(ParentCommand) as raised:
        StripThinkingMiddleware().wrap_model_call(request, handler)
    assert raised.value is error


@pytest.mark.asyncio
async def test_async_hook_does_not_catch_handler_exceptions() -> None:
    request, _ = _request()
    error = ParentCommand(Command(graph=Command.PARENT, goto="billing"))

    async def handler(req: ModelRequest) -> ModelResponse:
        raise error

    with pytest.raises(ParentCommand) as raised:
        await StripThinkingMiddleware().awrap_model_call(request, handler)
    assert raised.value is error
