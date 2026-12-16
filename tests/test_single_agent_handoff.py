"""Integration tests: the single-agent handoff pattern with `create_agent`.

A step-config middleware swaps the system prompt and tools by a state variable, as in
LangChain's handoffs docs. `StripThinkingMiddleware` comes after it, so no thinking block from
an earlier step reaches the model after a step change, while graph state keeps every block.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any, cast

import pytest

# The library's own signature mentions an unparameterized generic, which strict mode reports.
from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.types import Command
from typing_extensions import NotRequired

from agent_middleware import StripThinkingMiddleware
from tests.fakes import RecordingFakeModel

THINKING_TYPES = {"thinking", "redacted_thinking"}

TRIAGE_THINKING = {"type": "thinking", "thinking": "Billing question.", "signature": "sig-t"}
TRIAGE_REDACTED = {"type": "redacted_thinking", "data": "opaque-t"}
BILLING_THINKING = {"type": "thinking", "thinking": "Refund it.", "signature": "sig-b"}


class SupportState(AgentState[Any]):
    current_step: NotRequired[str]


@tool
def transfer_to_billing(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command[Any]:
    """Transfer the customer to the billing step."""
    return Command(
        update={
            "current_step": "billing",
            "messages": [ToolMessage("Transferred to billing.", tool_call_id=tool_call_id)],
        }
    )


@tool
def issue_refund(amount: int) -> str:
    """Issue a refund of the given amount."""
    return f"Refunded {amount}."


TOOLS: list[BaseTool] = [transfer_to_billing, issue_refund]
STEPS: dict[str, tuple[str, list[BaseTool]]] = {
    "triage": ("You are the triage step.", [transfer_to_billing]),
    "billing": ("You are the billing step.", [issue_refund]),
}


class StepConfigMiddleware(AgentMiddleware):
    """Swap the system prompt and tools according to `current_step`."""

    state_schema = SupportState

    def _configure(self, request: ModelRequest) -> ModelRequest:
        # langchain 1.1.3 types `state` as a bare generic, which strict mode reports.
        state = cast("dict[str, Any]", request.state)  # pyright: ignore[reportUnknownMemberType]
        step = str(state.get("current_step", "triage"))
        prompt, tools = STEPS[step]
        return request.override(system_message=SystemMessage(prompt), tools=list(tools))

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._configure(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._configure(request))


def _scripted_model() -> RecordingFakeModel:
    replies = [
        AIMessage(
            content=[TRIAGE_THINKING, TRIAGE_REDACTED, {"type": "text", "text": "Transferring."}],
            tool_calls=[{"name": "transfer_to_billing", "args": {}, "id": "call_transfer"}],
        ),
        AIMessage(
            content=[BILLING_THINKING, {"type": "text", "text": "Refunding."}],
            tool_calls=[{"name": "issue_refund", "args": {"amount": 20}, "id": "call_refund"}],
        ),
        AIMessage(content=[{"type": "text", "text": "Your refund of 20 is done."}]),
    ]
    return RecordingFakeModel(messages=iter(replies))


def _agent(model: RecordingFakeModel, *, strip: bool) -> Any:
    middleware: list[AgentMiddleware[Any, Any]] = [StepConfigMiddleware()]
    if strip:
        middleware.append(StripThinkingMiddleware())
    # Under langchain 1.1.3 the compiled graph's state type is partially unknown.
    agent: Any = create_agent(model, tools=TOOLS, middleware=middleware)  # pyright: ignore[reportUnknownVariableType]
    return agent


def _thinking_blocks(messages: list[BaseMessage]) -> list[Any]:
    blocks: list[Any] = []
    for message in messages:
        if isinstance(message, AIMessage) and isinstance(message.content, list):
            blocks.extend(
                block
                for block in message.content
                if isinstance(block, dict) and block.get("type") in THINKING_TYPES
            )
    return blocks


def _check_run(model: RecordingFakeModel, result: dict[str, Any]) -> None:
    assert len(model.calls) == 3

    # The step changed after the first call: the later calls see the billing prompt and tools.
    first, *after_step_change = model.calls
    assert first[0] == SystemMessage("You are the triage step.")
    assert model.tool_names[0] == ["transfer_to_billing"]
    for call, tool_names in zip(after_step_change, model.tool_names[1:], strict=True):
        assert call[0] == SystemMessage("You are the billing step.")
        assert tool_names == ["issue_refund"]

    # No thinking block reaches the model after the step change.
    for call in after_step_change:
        assert _thinking_blocks(call) == []
    # The stripped messages are still there, with their other content.
    assert any(
        isinstance(m, AIMessage) and m.content == [{"type": "text", "text": "Transferring."}]
        for m in after_step_change[0]
    )

    # State still holds every thinking block.
    assert result["current_step"] == "billing"
    assert _thinking_blocks(result["messages"]) == [
        TRIAGE_THINKING,
        TRIAGE_REDACTED,
        BILLING_THINKING,
    ]


def test_invoke_strips_thinking_after_step_change() -> None:
    model = _scripted_model()

    result = _agent(model, strip=True).invoke({"messages": [HumanMessage("Refund me 20.")]})

    _check_run(model, result)


@pytest.mark.asyncio
async def test_ainvoke_strips_thinking_after_step_change() -> None:
    model = _scripted_model()

    result = await _agent(model, strip=True).ainvoke({"messages": [HumanMessage("Refund me 20.")]})

    _check_run(model, result)


def test_without_middleware_thinking_reaches_the_model() -> None:
    """Control: the same run without `StripThinkingMiddleware` sends the thinking blocks."""
    model = _scripted_model()

    _agent(model, strip=False).invoke({"messages": [HumanMessage("Refund me 20.")]})

    assert _thinking_blocks(model.calls[1]) == [TRIAGE_THINKING, TRIAGE_REDACTED]
