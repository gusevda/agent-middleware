"""Paid tests: the single-agent handoff pattern on Claude Haiku 5.5.

One `create_agent` agent whose step-config middleware swaps the system prompt and tools when
`current_step` changes, as in `tests/test_single_agent_handoff.py`. The triage step thinks
and transfers; the next model call has the billing step's prompt and tools, with triage's
thinking block still in the history.

Without `StripThinkingMiddleware`, the API is expected to reject that call with the
thinking-signature 400. That 400 is why the README says the single-agent pattern is exposed
too, and why `StripThinkingMiddleware` exists. With it, the run completes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, cast

import anthropic
import pytest

# The library's own signature mentions an unparameterized generic, which strict mode reports.
from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.types import Command
from typing_extensions import NotRequired

from agent_middleware import StripThinkingMiddleware
from tests.live.support import RequestRecorder, thinking_blocks, thinking_model, tool_call_names

pytestmark = pytest.mark.live

TRIAGE_PROMPT = (
    "You are the triage step of a support team. When the customer's request is about a charge "
    "or a refund, call transfer_to_billing."
)
BILLING_PROMPT = (
    "You are the billing step of a support team. Refund duplicate charges with issue_refund."
)
REQUEST = "I was charged 20 twice for order 42. Please refund the duplicate charge of 20."

C1_NOT_REPRODUCED = (
    "STEP-CHANGE 400 DID NOT REPRODUCE: a thinking block from the triage step was sent to the "
    "model after the step change swapped the system prompt and tools, and the API accepted it. "
    "The README says the single-agent handoff pattern hits the thinking-signature 400, and that "
    "is the reason StripThinkingMiddleware exists. Do not release on this claim as it stands: "
    "report this result (model, date, langchain-anthropic version) so the motivation for "
    "StripThinkingMiddleware and the README's wording can be revisited."
)
INCONCLUSIVE = (
    "INCONCLUSIVE: no thinking block was sent to the model after the step change (the model did "
    "not think before transferring), so this run could not show the 400. Rerun the test."
)


class SupportState(AgentState[Any]):
    current_step: NotRequired[str]


@tool
def transfer_to_billing(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command[Any]:
    """Transfer the customer to the billing step, which handles charges and refunds."""
    return Command(
        update={
            "current_step": "billing",
            "messages": [ToolMessage("Transferred to billing.", tool_call_id=tool_call_id)],
        }
    )


@tool
def issue_refund(order_id: int, amount: int) -> str:
    """Refund `amount` on the order `order_id`."""
    return f"Refunded {amount} on order {order_id}."


TOOLS: list[BaseTool] = [transfer_to_billing, issue_refund]
STEPS: dict[str, tuple[str, list[BaseTool]]] = {
    "triage": (TRIAGE_PROMPT, [transfer_to_billing]),
    "billing": (BILLING_PROMPT, [issue_refund]),
}


class StepConfigMiddleware(AgentMiddleware):
    """Swap the system prompt and tools according to `current_step`."""

    state_schema = SupportState

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        state = cast("dict[str, Any]", request.state)
        prompt, tools = STEPS[str(state.get("current_step", "triage"))]
        return handler(request.override(system_message=SystemMessage(prompt), tools=list(tools)))


def _run(*, strip: bool, recorder: RequestRecorder) -> dict[str, Any]:
    middleware: list[AgentMiddleware[Any, Any]] = [StepConfigMiddleware()]
    if strip:
        middleware.append(StripThinkingMiddleware())
    agent: Any = create_agent(thinking_model(), tools=TOOLS, middleware=middleware)
    config: RunnableConfig = {"callbacks": [recorder]}
    return cast("dict[str, Any]", agent.invoke({"messages": [HumanMessage(REQUEST)]}, config))


def _is_signature_400(error: anthropic.BadRequestError) -> bool:
    text = str(error)
    return error.status_code == 400 and "signature" in text and "thinking" in text


def test_step_change_without_strip_thinking_gets_the_400() -> None:
    """Contrarian check: without `StripThinkingMiddleware` the step change gets the 400."""
    recorder = RequestRecorder()

    try:
        _run(strip=False, recorder=recorder)
    except anthropic.BadRequestError as error:
        if not _is_signature_400(error):
            raise
        # Reproduced. The rejected request had the billing prompt and triage's thinking.
        rejected = recorder.requests[-1]
        assert rejected[0].text == BILLING_PROMPT
        assert thinking_blocks(rejected)
        return

    after_step_change = recorder.with_system_prefix(BILLING_PROMPT)
    if not any(thinking_blocks(request) for request in after_step_change):
        pytest.fail(INCONCLUSIVE)
    pytest.fail(C1_NOT_REPRODUCED)


def test_step_change_with_strip_thinking_has_no_400() -> None:
    recorder = RequestRecorder()

    result = _run(strip=True, recorder=recorder)  # A 400 would raise here.

    messages = cast("list[AnyMessage]", result["messages"])
    assert result["current_step"] == "billing"
    names = tool_call_names(messages)
    assert names.count("transfer_to_billing") == 1
    assert "issue_refund" in names
    # Triage thought before transferring, and state keeps that thinking; no request after the
    # step change carried any.
    [transfer] = [m for m in messages if "transfer_to_billing" in tool_call_names([m])]
    assert thinking_blocks([transfer]), INCONCLUSIVE
    after_step_change = recorder.with_system_prefix(BILLING_PROMPT)
    assert after_step_change
    for request in after_step_change:
        assert thinking_blocks(request) == []
