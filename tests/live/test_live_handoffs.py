"""Paid tests: the handoff graph regressions and the README's example, on Claude Haiku 5.5.

The three regression scenarios of `tests/test_handoff_graph.py`, as real multi-turn
conversations with thinking on, in the example graph (`examples/handoff_graph.py`) with a
thinking model:

- the thinking-signature 400 when billing hands back to triage;
- agents claiming each other's actions;
- the double handoff ("charged twice" after a password question).

The assertions are structural (which tools were called, how many transfers, no error, what
each request to the model held), never the model's exact words.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agent_middleware._agent_view import BRACKET_SYSTEM_NOTE
from examples import handoff_graph
from tests.live.support import (
    RequestRecorder,
    thinking_blocks,
    thinking_model,
    tool_call_names,
    tool_calls,
)

pytestmark = pytest.mark.live

TRIAGE = "You are the triage agent"
BILLING = "You are the billing agent"
DOUBLE_HANDOFF_TURNS = ["How do I reset my password?", "I was charged twice for order 42."]
REFUND_NOT_EXERCISED = (
    "SCENARIO NOT EXERCISED: billing did not successfully refund order 42 (an issue_refund call "
    "for order 42 with a non-error result), so this run could not check that triage is not "
    "shown billing's refund as its own action. Rerun the test."
)


@pytest.fixture(autouse=True)
def fresh_ledger() -> Iterator[None]:
    handoff_graph.REFUNDED.clear()
    yield
    handoff_graph.REFUNDED.clear()


class Conversation:
    """One run of the example graph with a thinking model, recording every model request."""

    def __init__(self, thread_id: str) -> None:
        self.recorder = RequestRecorder()
        self.graph: Any = handoff_graph.build_graph(thinking_model())
        self.config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [self.recorder],
        }

    def say(self, text: str) -> None:
        self.graph.invoke({"messages": [HumanMessage(text)]}, self.config)

    @property
    def values(self) -> dict[str, Any]:
        return cast("dict[str, Any]", self.graph.get_state(self.config).values)

    @property
    def messages(self) -> list[AnyMessage]:
        return cast("list[AnyMessage]", self.values["messages"])


def _texts(request: Sequence[BaseMessage]) -> list[str]:
    return [m.text for m in request if isinstance(m, AIMessage)]


def _refunded_order_42(messages: Sequence[BaseMessage]) -> bool:
    """Billing called `issue_refund` for order 42 and the tool reported a refund, not an error."""
    refund_ids = {
        call["id"]
        for m in messages
        if isinstance(m, AIMessage) and m.name == "billing"
        for call in m.tool_calls
        if call["name"] == "issue_refund" and call["args"].get("order_id") == 42
    }
    refunded = any(
        isinstance(m, ToolMessage)
        and m.tool_call_id in refund_ids
        and m.status != "error"
        and m.text.startswith("Refunded ")
        for m in messages
    )
    return refunded and 42 in handoff_graph.REFUNDED


def _check_no_thinking_sent(conversation: Conversation) -> None:
    assert conversation.recorder.requests, "no model request was recorded"
    for request in conversation.recorder.requests:
        assert thinking_blocks(request) == [], "a thinking block was sent to the model"


def _check_only_own_tool_calls(request: Sequence[BaseMessage], agent: str) -> None:
    """The request holds no other agent's tool call, and no result of one."""
    others = {c["id"] for c in tool_calls(request) if c["agent"] != agent}
    assert others == set(), f"{agent} was sent another agent's tool calls"
    assert all(not (isinstance(m, AIMessage) and m.tool_calls and m.name != agent) for m in request)


def _back_and_forth() -> Conversation:
    conversation = Conversation("live-back-and-forth")
    for text in handoff_graph.TURNS:
        conversation.say(text)
    return conversation


def test_thinking_400_billing_back_to_triage() -> None:
    """Regression: the thinking-signature 400 when billing hands back to triage."""
    conversation = _back_and_forth()  # A 400 would raise here.

    messages = conversation.messages
    assert tool_call_names(messages).count("transfer_to_billing") == 1
    assert tool_call_names(messages).count("transfer_to_triage") == 1
    assert conversation.values["active_agent"] == "triage"
    last = messages[-1]
    assert isinstance(last, AIMessage)
    assert last.name == "triage"
    assert not last.tool_calls

    billing_thought = [
        m
        for m in messages
        if isinstance(m, AIMessage) and m.name == "billing" and thinking_blocks([m])
    ]
    assert billing_thought, (
        "INCONCLUSIVE: billing did not think, so no billing thinking block was in the history "
        "when triage was called and this run could not show the 400. Rerun the test."
    )
    # Triage was called after billing thought, and nothing it was sent held a thinking block.
    assert len(conversation.recorder.with_system_prefix(TRIAGE)) >= 2
    _check_no_thinking_sent(conversation)


def test_agents_see_only_their_own_actions() -> None:
    """Regression: "I made a mistaken transfer" and "I issued the refund myself"."""
    conversation = _back_and_forth()
    messages = conversation.messages
    triage_calls = {c["id"] for c in tool_calls(messages) if c["agent"] == "triage"}
    billing_calls = {c["id"] for c in tool_calls(messages) if c["agent"] == "billing"}
    assert triage_calls
    assert _refunded_order_42(messages), REFUND_NOT_EXERCISED

    triage_requests = conversation.recorder.with_system_prefix(TRIAGE)
    billing_requests = conversation.recorder.with_system_prefix(BILLING)
    assert triage_requests
    assert billing_requests
    for request in triage_requests:
        assert BRACKET_SYSTEM_NOTE in request[0].text
        _check_only_own_tool_calls(request, "triage")
        results = {m.tool_call_id for m in request if isinstance(m, ToolMessage)}
        assert results.isdisjoint(billing_calls), "triage was sent billing's tool results"
    for request in billing_requests:
        assert BRACKET_SYSTEM_NOTE in request[0].text
        _check_only_own_tool_calls(request, "billing")
        results = {m.tool_call_id for m in request if isinstance(m, ToolMessage)}
        assert results.isdisjoint(triage_calls), "billing was sent triage's tool results"

    # After the handoff back, triage sees billing's text replies, labelled.
    after_handoff = triage_requests[-1]
    assert any(text.startswith("[billing agent]: ") for text in _texts(after_handoff))
    assert isinstance(after_handoff[-1], HumanMessage)
    assert after_handoff[-1].text == handoff_graph.TURNS[-1]
    _check_no_thinking_sent(conversation)


def test_double_handoff_charged_twice_after_password_question() -> None:
    """Regression: the double handoff ("charged twice" after a password question)."""
    conversation = Conversation("live-double-handoff")

    conversation.say(DOUBLE_HANDOFF_TURNS[0])
    assert tool_call_names(conversation.messages) == [], "triage did not answer by itself"
    conversation.say(DOUBLE_HANDOFF_TURNS[1])

    messages = conversation.messages
    names = tool_call_names(messages)
    assert names.count("transfer_to_billing") == 1
    assert names.count("transfer_to_triage") == 0
    assert conversation.values["active_agent"] == "billing"
    last = messages[-1]
    assert isinstance(last, AIMessage)
    assert last.name == "billing"

    # Billing's first request: the password exchange with triage's reply labelled, then the
    # new question; triage's transfer and its result are left out.
    first_billing = conversation.recorder.with_system_prefix(BILLING)[0]
    _check_only_own_tool_calls(first_billing, "billing")
    assert not any(isinstance(m, ToolMessage) for m in first_billing)
    assert any(text.startswith("[triage agent]: ") for text in _texts(first_billing))
    assert isinstance(first_billing[-1], HumanMessage)
    assert first_billing[-1].text == DOUBLE_HANDOFF_TURNS[1]
    _check_no_thinking_sent(conversation)


def test_readme_example_runs_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    """`examples/handoff_graph.py` as the README runs it: its own model, both turns."""
    handoff_graph.main()

    lines = capsys.readouterr().out.splitlines()
    user_lines = [i for i, line in enumerate(lines) if line.startswith("user: ")]
    assert [lines[i] for i in user_lines] == [f"user: {text}" for text in handoff_graph.TURNS]
    # The line after each user turn starts the reply, prefixed with the agent that wrote it:
    # billing after "charged twice", triage after the password question.
    replies = [lines[i + 1] for i in user_lines]
    assert replies[0].startswith("billing:")
    assert replies[1].startswith("triage:")
