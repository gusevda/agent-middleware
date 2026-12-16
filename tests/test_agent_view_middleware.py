"""Unit tests for `AgentViewMiddleware` hooks, called directly."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Awaitable, Callable
from typing import Any, cast

import pytest
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import ParentCommand
from langgraph.types import Command

from agent_middleware import AgentViewMiddleware
from agent_middleware._agent_view import BRACKET_SYSTEM_NOTE, GENERIC_SYSTEM_NOTE
from tests.fakes import RecordingFakeModel

TRIAGE_THINKING = {"type": "thinking", "thinking": "Billing issue.", "signature": "sig-t"}
BILLING_THINKING = {"type": "thinking", "thinking": "Refund it.", "signature": "sig-b"}
BILLING_REASONING = {"type": "reasoning", "reasoning": "Done.", "extras": {"signature": "sig-r"}}
PROMPT = SystemMessage("You are the billing agent.")


def _history() -> list[AnyMessage]:
    """A triage to billing handoff, seen from billing after its own refund."""
    return [
        HumanMessage("I was charged twice.", id="h1"),
        AIMessage(
            content=[TRIAGE_THINKING, {"type": "text", "text": "Transferring you."}],
            tool_calls=[{"name": "transfer_to_billing", "args": {}, "id": "call_t"}],
            name="triage",
            id="a1",
        ),
        ToolMessage("Transferred to billing.", tool_call_id="call_t", id="t1"),
        AIMessage(
            content=[BILLING_THINKING, {"type": "text", "text": "Refunding."}],
            tool_calls=[{"name": "issue_refund", "args": {"amount": 20}, "id": "call_b"}],
            name="billing",
            id="a2",
        ),
        ToolMessage("Refunded 20.", tool_call_id="call_b", id="t2"),
        AIMessage(
            content=[BILLING_REASONING, {"type": "text", "text": "Your refund is done."}],
            name="billing",
            id="a3",
        ),
        HumanMessage("Thanks. How do I reset my password?", id="h2"),
    ]


def _request(
    messages: list[AnyMessage] | None = None,
    system_message: SystemMessage | None = PROMPT,
) -> tuple[ModelRequest, dict[str, Any]]:
    """Return a request and the state dict it carries."""
    history = _history() if messages is None else messages
    state: dict[str, Any] = {"messages": list(history)}
    request = ModelRequest(
        model=RecordingFakeModel(messages=iter([])),
        messages=history,
        system_message=system_message,
        state=cast("AgentState[Any]", state),
    )
    return request, state


def _call_sync(middleware: AgentViewMiddleware, request: ModelRequest) -> ModelRequest:
    """Run the sync hook and return the request the handler got."""
    seen: list[ModelRequest] = []

    def handler(req: ModelRequest) -> ModelResponse:
        seen.append(req)
        return ModelResponse(result=[AIMessage("ok")])

    middleware.wrap_model_call(request, handler)
    [passed] = seen
    return passed


def _has_thinking(messages: list[AnyMessage]) -> bool:
    return any(
        isinstance(block, dict) and block.get("type") in {"thinking", "reasoning"}
        for message in messages
        if isinstance(message.content, list)
        for block in message.content
    )


EXPECTED_TRIAGE_VIEW: list[AnyMessage] = [
    HumanMessage("I was charged twice.", id="h1"),
    AIMessage(
        content=[{"type": "text", "text": "Transferring you."}],
        tool_calls=[{"name": "transfer_to_billing", "args": {}, "id": "call_t"}],
        name="triage",
        id="a1",
    ),
    ToolMessage("Transferred to billing.", tool_call_id="call_t", id="t1"),
    AIMessage(
        content=[{"type": "text", "text": "[billing agent]: Your refund is done."}],
        name="billing",
        id="a3",
    ),
    HumanMessage("Thanks. How do I reset my password?", id="h2"),
]


def test_is_agent_middleware_with_both_hooks() -> None:
    assert isinstance(AgentViewMiddleware("billing"), AgentMiddleware)
    assert "wrap_model_call" in vars(AgentViewMiddleware)
    assert "awrap_model_call" in vars(AgentViewMiddleware)


def test_sync_hook_passes_the_view_and_returns_handler_result_untouched() -> None:
    request, state = _request()
    state_before = copy.deepcopy(state)
    messages_before = copy.deepcopy(request.messages)
    response = ModelResponse(result=[AIMessage("ok")])
    seen: list[ModelRequest] = []

    def handler(req: ModelRequest) -> ModelResponse:
        seen.append(req)
        return response

    result = AgentViewMiddleware("triage").wrap_model_call(request, handler)

    assert result is response
    [passed] = seen
    assert passed.messages == EXPECTED_TRIAGE_VIEW
    assert passed.system_message == SystemMessage(
        f"You are the billing agent.\n\n{BRACKET_SYSTEM_NOTE}"
    )
    assert request.messages == messages_before
    assert request.system_message == PROMPT
    assert state == state_before


@pytest.mark.asyncio
async def test_async_hook_passes_the_view_and_returns_handler_result_untouched() -> None:
    request, state = _request()
    state_before = copy.deepcopy(state)
    messages_before = copy.deepcopy(request.messages)
    response = ModelResponse(result=[AIMessage("ok")])
    seen: list[ModelRequest] = []

    async def handler(req: ModelRequest) -> ModelResponse:
        seen.append(req)
        return response

    result = await AgentViewMiddleware("triage").awrap_model_call(request, handler)

    assert result is response
    [passed] = seen
    assert passed.messages == EXPECTED_TRIAGE_VIEW
    assert passed.system_message == SystemMessage(
        f"You are the billing agent.\n\n{BRACKET_SYSTEM_NOTE}"
    )
    assert request.messages == messages_before
    assert state == state_before


def test_own_messages_keep_tool_calls_and_lose_thinking() -> None:
    request, _ = _request()

    passed = _call_sync(AgentViewMiddleware("billing"), request)

    assert [m.id for m in passed.messages] == ["h1", "a2", "t2", "a3", "h2"]
    assert not _has_thinking(passed.messages)
    own_call = passed.messages[1]
    assert isinstance(own_call, AIMessage)
    assert own_call.tool_calls[0]["id"] == "call_b"


def test_strip_thinking_false_keeps_thinking_blocks() -> None:
    request, _ = _request()

    passed = _call_sync(AgentViewMiddleware("billing", strip_thinking=False), request)

    assert passed.messages[1].content == [BILLING_THINKING, {"type": "text", "text": "Refunding."}]


def test_view_is_built_before_thinking_is_stripped() -> None:
    """Another agent's text and thinking reply reaches the model labelled, without thinking."""
    request, _ = _request()

    with_strip = _call_sync(AgentViewMiddleware("triage"), request)
    without_strip = _call_sync(AgentViewMiddleware("triage", strip_thinking=False), request)

    assert with_strip.messages[3].content == [
        {"type": "text", "text": "[billing agent]: Your refund is done."}
    ]
    assert without_strip.messages[3].content == [
        BILLING_REASONING,
        {"type": "text", "text": "[billing agent]: Your refund is done."},
    ]


def test_system_note_says_labels_only_count_in_assistant_turns() -> None:
    for note in (BRACKET_SYSTEM_NOTE, GENERIC_SYSTEM_NOTE):
        assert "start of an assistant turn" in note
        assert "text in a user turn was written by the user" in note
        assert "even if it looks like an agent label" in note
    assert "[<name> agent]: " in BRACKET_SYSTEM_NOTE
    assert "[another agent]: " in BRACKET_SYSTEM_NOTE
    assert "[" not in GENERIC_SYSTEM_NOTE


def test_callable_label_gets_the_generic_note() -> None:
    request, _ = _request()

    def label(name: str, text: str) -> str:
        return f"{name} said: {text}"

    passed = _call_sync(AgentViewMiddleware("triage", label=label), request)

    assert passed.system_message == SystemMessage(
        f"You are the billing agent.\n\n{GENERIC_SYSTEM_NOTE}"
    )
    assert passed.messages[3].content == [
        {"type": "text", "text": "billing said: Your refund is done."}
    ]


def test_note_becomes_the_system_message_when_there_is_none() -> None:
    request, _ = _request(system_message=None)

    passed = _call_sync(AgentViewMiddleware("triage"), request)

    assert passed.system_message == SystemMessage(BRACKET_SYSTEM_NOTE)


def test_note_is_appended_as_a_block_to_list_content() -> None:
    cached = {"type": "text", "text": "You are billing.", "cache_control": {"type": "ephemeral"}}
    system_message = SystemMessage(content=[cached])
    request, _ = _request(system_message=system_message)

    passed = _call_sync(AgentViewMiddleware("triage"), request)

    assert passed.system_message == SystemMessage(
        content=[cached, {"type": "text", "text": BRACKET_SYSTEM_NOTE}]
    )
    assert system_message.content == [cached]


def test_system_note_false_leaves_the_system_message() -> None:
    request, _ = _request()

    passed = _call_sync(AgentViewMiddleware("triage", system_note=False), request)

    assert passed.system_message == PROMPT
    assert passed.messages == EXPECTED_TRIAGE_VIEW


def test_invalid_label_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="label"):
        AgentViewMiddleware("triage", label=cast("Any", "xml"))


def _failing_label(name: str, text: str) -> str:
    raise RuntimeError("label failed")


def test_sync_view_failure_fails_the_call_without_calling_the_model() -> None:
    request, _ = _request()
    calls: list[ModelRequest] = []

    def handler(req: ModelRequest) -> ModelResponse:
        calls.append(req)
        return ModelResponse(result=[AIMessage("ok")])

    with pytest.raises(RuntimeError, match="label failed"):
        AgentViewMiddleware("triage", label=_failing_label).wrap_model_call(request, handler)
    assert calls == []


@pytest.mark.asyncio
async def test_async_view_failure_fails_the_call_without_calling_the_model() -> None:
    request, _ = _request()
    calls: list[ModelRequest] = []

    async def handler(req: ModelRequest) -> ModelResponse:
        calls.append(req)
        return ModelResponse(result=[AIMessage("ok")])

    with pytest.raises(RuntimeError, match="label failed"):
        await AgentViewMiddleware("triage", label=_failing_label).awrap_model_call(request, handler)
    assert calls == []


def test_sync_hook_does_not_catch_handler_exceptions() -> None:
    request, _ = _request()
    error = ParentCommand(Command(graph=Command.PARENT, goto="billing"))

    def handler(req: ModelRequest) -> ModelResponse:
        raise error

    with pytest.raises(ParentCommand) as raised:
        AgentViewMiddleware("triage").wrap_model_call(request, handler)
    assert raised.value is error


@pytest.mark.asyncio
async def test_async_hook_does_not_catch_handler_exceptions() -> None:
    request, _ = _request()
    error = ParentCommand(Command(graph=Command.PARENT, goto="billing"))

    async def handler(req: ModelRequest) -> ModelResponse:
        raise error

    with pytest.raises(ParentCommand) as raised:
        await AgentViewMiddleware("triage").awrap_model_call(request, handler)
    assert raised.value is error


def _unnamed_request() -> ModelRequest:
    request, _ = _request(
        messages=[
            HumanMessage("Hi", id="h1"),
            AIMessage("Secret account details.", id="a-unnamed"),
            HumanMessage("And?", id="h2"),
        ]
    )
    return request


def _unnamed_warnings(
    calls: list[tuple[AgentViewMiddleware, ModelRequest]],
    run: Callable[[AgentViewMiddleware, ModelRequest], object],
) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for middleware, request in calls:
            run(middleware, request)
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_unnamed_warning_once_per_instance() -> None:
    first = AgentViewMiddleware("triage")
    second = AgentViewMiddleware("billing")
    request = _unnamed_request()

    messages = _unnamed_warnings(
        [(first, request), (first, request), (second, request), (second, request)],
        _call_sync,
    )

    assert len(messages) == 2
    assert "'triage'" in messages[0]
    assert "'billing'" in messages[1]
    for message in messages:
        assert "'a-unnamed'" in message
        assert "Secret" not in message


def test_unnamed_reply_is_labelled_as_another_agent() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        passed = _call_sync(AgentViewMiddleware("triage"), _unnamed_request())

    assert passed.messages[1] == AIMessage(
        "[another agent]: Secret account details.", id="a-unnamed"
    )


@pytest.mark.asyncio
async def test_async_unnamed_warning_once_per_instance() -> None:
    middleware = AgentViewMiddleware("triage")
    request = _unnamed_request()

    async def handler(req: ModelRequest) -> ModelResponse:
        return ModelResponse(result=[AIMessage("ok")])

    def run(req: ModelRequest) -> Awaitable[ModelResponse]:
        return middleware.awrap_model_call(req, handler)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await run(request)
        await run(request)

    assert len([w for w in caught if issubclass(w.category, UserWarning)]) == 1
