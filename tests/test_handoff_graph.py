"""Integration tests: `AgentViewMiddleware` in a LangGraph handoff graph.

Two `create_agent` agents, triage and billing, are nodes of a parent `StateGraph`. Their
transfer tools return `Command(graph=Command.PARENT)`, and both agents share the parent's
message history. Each agent has `AgentViewMiddleware` last in its middleware list and its own
recording fake model, scripted by hand, so the tests can check what each model received.

The scenarios are scripted versions of three failures seen with a real model: a thinking
block from one agent sent to another (an API 400), an agent taking credit or blame for the
other agent's tool calls, and a second handoff after an earlier, unrelated question.
"""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Sequence
from typing import Any, Literal, cast

import pytest

# The library's own signature mentions an unparameterized generic, which strict mode reports.
from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
)
from langchain.tools import ToolRuntime
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph  # pyright: ignore[reportMissingTypeStubs]
from langgraph.runtime import Runtime
from langgraph.types import Command
from typing_extensions import NotRequired

from agent_middleware import AgentViewMiddleware
from agent_middleware._agent_view import BRACKET_SYSTEM_NOTE
from tests.fakes import RecordingFakeModel

Mode = Literal["invoke", "stream", "ainvoke", "astream"]
MODES: list[Mode] = ["invoke", "stream", "ainvoke", "astream"]
THINKING_TYPES = {"thinking", "redacted_thinking", "reasoning"}


class HandoffState(AgentState[Any]):
    """The parent graph's state: the shared messages and the agent to route the next turn to."""

    active_agent: NotRequired[str]


def _messages(state: AgentState[Any]) -> list[AnyMessage]:
    return list(cast("Sequence[AnyMessage]", state["messages"]))


def _transfer(to: str, runtime: ToolRuntime[None, AgentState[Any]]) -> Command[Any]:
    """Hand off to `to`, carrying the agent's messages and the tool result to the parent."""
    result = ToolMessage(f"Transferred to {to}.", tool_call_id=runtime.tool_call_id)
    return Command(
        graph=Command.PARENT,
        goto=to,
        update={"messages": [*_messages(runtime.state), result], "active_agent": to},
    )


@tool
def transfer_to_billing(runtime: ToolRuntime[None, AgentState[Any]]) -> Command[Any]:
    """Transfer the customer to the billing agent."""
    return _transfer("billing", runtime)


@tool
def transfer_to_triage(runtime: ToolRuntime[None, AgentState[Any]]) -> Command[Any]:
    """Transfer the customer to the triage agent."""
    return _transfer("triage", runtime)


@tool
def issue_refund(amount: int) -> str:
    """Issue a refund of the given amount."""
    return f"Refunded {amount}."


class StateProbe(AgentMiddleware):
    """Record the agent's own state messages after each model call."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[list[AnyMessage]] = []

    def after_model(self, state: AgentState[Any], runtime: Runtime[None]) -> dict[str, Any] | None:
        self.snapshots.append(_messages(state))
        return None


class Agent:
    """One agent of the graph: its scripted model, state probe and middleware."""

    def __init__(
        self,
        name: str,
        replies: Sequence[AIMessage],
        tools: Sequence[BaseTool],
        before_view: Sequence[AgentMiddleware[Any, Any]] = (),
    ) -> None:
        self.name = name
        self.model = RecordingFakeModel(messages=iter(replies))
        self.probe = StateProbe()
        middleware: list[AgentMiddleware[Any, Any]] = [
            self.probe,
            *before_view,
            AgentViewMiddleware(name),
        ]
        graph: Any = create_agent(
            self.model,
            tools=list(tools),
            system_prompt=f"You are the {name} agent.",
            middleware=middleware,
            name=name,
        )
        self.graph = graph


def _parent(triage: Agent, billing: Agent) -> Any:
    builder: Any = StateGraph(HandoffState)
    builder.add_node("triage", triage.graph, destinations=("billing",))
    builder.add_node("billing", billing.graph, destinations=("triage",))

    def route(state: dict[str, Any]) -> str:
        return str(state.get("active_agent", "triage"))

    builder.add_conditional_edges(START, route, ["triage", "billing"])
    builder.add_edge("triage", END)
    builder.add_edge("billing", END)
    return builder.compile(checkpointer=InMemorySaver())


CONFIG: RunnableConfig = {"configurable": {"thread_id": "conversation"}}


async def _drain_async(graph: Any, payload: dict[str, Any]) -> None:
    async for _ in graph.astream(payload, CONFIG):
        pass


def _run(graph: Any, turns: Sequence[str], mode: Mode) -> list[AnyMessage]:
    """Send each user turn to the graph in `mode`, and return the parent's final messages."""
    for text in turns:
        payload: dict[str, Any] = {"messages": [HumanMessage(text)]}
        if mode == "invoke":
            graph.invoke(payload, CONFIG)
        elif mode == "stream":
            for _ in graph.stream(payload, CONFIG):
                pass
        elif mode == "ainvoke":
            asyncio.run(graph.ainvoke(payload, CONFIG))
        else:
            asyncio.run(_drain_async(graph, payload))
    return cast("list[AnyMessage]", graph.get_state(CONFIG).values["messages"])


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _thinking(thought: str, signature: str) -> dict[str, str]:
    return {"type": "thinking", "thinking": thought, "signature": signature}


def _call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _thinking_blocks(messages: Sequence[BaseMessage]) -> list[Any]:
    return [
        block
        for message in messages
        if isinstance(message.content, list)
        for block in message.content
        if isinstance(block, dict) and block.get("type") in THINKING_TYPES
    ]


def _by_id(messages: Sequence[BaseMessage], message_id: str) -> BaseMessage:
    [message] = [m for m in messages if m.id == message_id]
    return message


def _check_every_call(agent: Agent) -> None:
    """Checks that hold for every model call of every agent."""
    for call in agent.model.calls:
        system, *rest = call
        assert system == SystemMessage(f"You are the {agent.name} agent.\n\n{BRACKET_SYSTEM_NOTE}")
        assert _thinking_blocks(call) == []
        assert not isinstance(rest[-1], AIMessage)
        for message in rest:
            if isinstance(message, AIMessage) and message.tool_calls:
                assert message.name == agent.name


# Billing and back: triage hands off to billing, billing refunds and replies, the user asks
# an unrelated question, and billing hands back to triage. Every agent reply thinks.

TRIAGE_1_THINKING = _thinking("A double charge is a billing matter.", "sig-triage-1")
BILLING_1_THINKING = _thinking("Refund the duplicate charge.", "sig-billing-1")
BILLING_2_THINKING = _thinking("The refund went through.", "sig-billing-2")
BILLING_3_THINKING = _thinking("Passwords are for triage.", "sig-billing-3")
TRIAGE_2_THINKING = _thinking("Explain the reset link.", "sig-triage-2")

BACK_AND_FORTH_TURNS = ["I was charged twice for order 42.", "Thanks. How do I reset my password?"]


def _back_and_forth() -> tuple[Agent, Agent]:
    triage = Agent(
        "triage",
        [
            AIMessage(
                id="triage-1",
                content=[TRIAGE_1_THINKING, _text("Let me transfer you to billing.")],
                tool_calls=[_call("transfer_to_billing", "call_to_billing")],
            ),
            AIMessage(
                id="triage-2",
                content=[TRIAGE_2_THINKING, _text("Use the reset link on the sign-in page.")],
            ),
        ],
        [transfer_to_billing],
    )
    billing = Agent(
        "billing",
        [
            AIMessage(
                id="billing-1",
                content=[BILLING_1_THINKING, _text("I can see two charges. Refunding one.")],
                tool_calls=[_call("issue_refund", "call_refund", amount=42)],
            ),
            AIMessage(
                id="billing-2",
                content=[BILLING_2_THINKING, _text("I refunded the duplicate charge.")],
            ),
            AIMessage(
                id="billing-3",
                content=[BILLING_3_THINKING, _text("Triage can help with that.")],
                tool_calls=[_call("transfer_to_triage", "call_to_triage")],
            ),
        ],
        [issue_refund, transfer_to_triage],
    )
    return triage, billing


@pytest.mark.parametrize("mode", MODES)
def test_no_thinking_reaches_the_model_after_billing_to_triage(mode: Mode) -> None:
    """Regression: the thinking-signature 400 when billing hands back to triage."""
    triage, billing = _back_and_forth()

    _run(_parent(triage, billing), BACK_AND_FORTH_TURNS, mode)

    assert len(triage.model.calls) == 2
    assert len(billing.model.calls) == 3
    for agent in (triage, billing):
        _check_every_call(agent)
    # Billing's text-and-thinking reply reaches triage labelled, as text only.
    after_handoff = triage.model.calls[1]
    assert _by_id(after_handoff, "billing-2").content == [
        _text("[billing agent]: I refunded the duplicate charge.")
    ]


@pytest.mark.parametrize("mode", MODES)
def test_other_agents_tool_calls_are_absent_and_replies_labelled(mode: Mode) -> None:
    """Regression: "I made a mistaken transfer" and "I issued the refund myself"."""
    triage, billing = _back_and_forth()

    _run(_parent(triage, billing), BACK_AND_FORTH_TURNS, mode)

    # Billing never sees triage's transfer: neither the call nor its result.
    first_billing_call = billing.model.calls[0]
    assert [type(m) for m in first_billing_call] == [SystemMessage, HumanMessage]
    assert first_billing_call[1].content == "I was charged twice for order 42."

    # Triage never sees billing's refund or transfer, only billing's labelled replies.
    triage_after = triage.model.calls[1]
    assert [m.id for m in triage_after if isinstance(m, AIMessage)] == ["triage-1", "billing-2"]
    assert [type(m) for m in triage_after[1:]] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        HumanMessage,
    ]
    tool_results = [m for m in triage_after if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_results] == ["call_to_billing"]
    assert triage_after[-1].content == "Thanks. How do I reset my password?"
    assert all("Refunded" not in str(m.content) for m in triage_after)

    # Billing's own refund call and result stay in billing's view.
    second_billing_call = billing.model.calls[1]
    own = _by_id(second_billing_call, "billing-1")
    assert isinstance(own, AIMessage)
    assert own.tool_calls == [_call("issue_refund", "call_refund", amount=42)]
    assert own.content == [_text("I can see two charges. Refunding one.")]


@pytest.mark.parametrize("mode", MODES)
def test_state_keeps_the_original_messages(mode: Mode) -> None:
    triage, billing = _back_and_forth()

    parent_messages = _run(_parent(triage, billing), BACK_AND_FORTH_TURNS, mode)

    originals: dict[str, tuple[str, list[Any], list[str]]] = {
        "triage-1": (
            "triage",
            [TRIAGE_1_THINKING, _text("Let me transfer you to billing.")],
            ["call_to_billing"],
        ),
        "billing-1": (
            "billing",
            [BILLING_1_THINKING, _text("I can see two charges. Refunding one.")],
            ["call_refund"],
        ),
        "billing-2": (
            "billing",
            [BILLING_2_THINKING, _text("I refunded the duplicate charge.")],
            [],
        ),
        "billing-3": (
            "billing",
            [BILLING_3_THINKING, _text("Triage can help with that.")],
            ["call_to_triage"],
        ),
        "triage-2": (
            "triage",
            [TRIAGE_2_THINKING, _text("Use the reset link on the sign-in page.")],
            [],
        ),
    }

    def check(messages: Sequence[AnyMessage], ids: Sequence[str]) -> None:
        for message_id in ids:
            message = _by_id(messages, message_id)
            assert isinstance(message, AIMessage)
            name, content, call_ids = originals[message_id]
            assert message.name == name
            assert message.content == content
            assert [c["id"] for c in message.tool_calls] == call_ids

    # Parent state: every original message, thinking and tool calls included, in order.
    assert [m.id for m in parent_messages if isinstance(m, AIMessage)] == list(originals)
    check(parent_messages, list(originals))
    assert [m.tool_call_id for m in parent_messages if isinstance(m, ToolMessage)] == [
        "call_to_billing",
        "call_refund",
        "call_to_triage",
    ]
    assert all("agent]:" not in str(m.content) for m in parent_messages)

    # Agent state: each agent's own state holds the other agent's originals.
    check(triage.probe.snapshots[-1], list(originals))
    check(billing.probe.snapshots[-1], ["triage-1", "billing-1", "billing-2", "billing-3"])


# The double handoff: a password question that triage answers, then "charged twice", which
# triage hands to billing once. Billing must not see triage's transfer as its own.

DOUBLE_HANDOFF_TURNS = ["How do I reset my password?", "I was charged twice for order 42."]


def _double_handoff() -> tuple[Agent, Agent]:
    triage = Agent(
        "triage",
        [
            AIMessage(
                id="triage-1",
                content=[
                    _thinking("A password question.", "sig-1"),
                    _text("Use the reset link on the sign-in page."),
                ],
            ),
            AIMessage(
                id="triage-2",
                content=[
                    _thinking("A billing matter.", "sig-2"),
                    _text("Let me transfer you to billing."),
                ],
                tool_calls=[_call("transfer_to_billing", "call_to_billing")],
            ),
        ],
        [transfer_to_billing],
    )
    billing = Agent(
        "billing",
        [AIMessage(id="billing-1", content="I can see two charges on order 42.")],
        [issue_refund, transfer_to_triage],
    )
    return triage, billing


@pytest.mark.parametrize("mode", MODES)
def test_double_handoff_charged_twice_after_password_question(mode: Mode) -> None:
    """Regression: the double handoff ("charged twice" after a password question)."""
    triage, billing = _double_handoff()

    parent_messages = _run(_parent(triage, billing), DOUBLE_HANDOFF_TURNS, mode)

    for agent in (triage, billing):
        _check_every_call(agent)
    [billing_call] = billing.model.calls
    assert billing_call[1:] == [
        HumanMessage("How do I reset my password?", id=billing_call[1].id),
        AIMessage(
            content=[_text("[triage agent]: Use the reset link on the sign-in page.")],
            name="triage",
            id="triage-1",
        ),
        HumanMessage("I was charged twice for order 42.", id=billing_call[3].id),
    ]
    assert len(triage.model.calls) == 2
    transfers = [m for m in parent_messages if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in transfers] == ["call_to_billing"]
    assert isinstance(parent_messages[-1], AIMessage)
    assert parent_messages[-1].name == "billing"


# Other middleware, with `AgentViewMiddleware` last (innermost).


def _unnamed_warnings(caught: Sequence[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if "with no name" in str(w.message)]


@pytest.mark.parametrize("mode", MODES)
def test_with_summarization_middleware(mode: Mode) -> None:
    triage, _ = _double_handoff()
    summarizer = GenericFakeChatModel(
        messages=iter([AIMessage("The user asked about a password and a double charge.")])
    )
    summarization = SummarizationMiddleware(
        summarizer, trigger=("messages", 5), keep=("messages", 2)
    )
    billing = Agent(
        "billing",
        [AIMessage(id="billing-1", content="I can see two charges on order 42.")],
        [issue_refund, transfer_to_triage],
        before_view=[summarization],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(_parent(triage, billing), DOUBLE_HANDOFF_TURNS, mode)

    _check_every_call(billing)
    # Billing's state was summarized down to the summary plus triage's transfer and its
    # result. The view keeps the summary unchanged and drops triage's transfer pair.
    [billing_call] = billing.model.calls
    [summary] = billing_call[1:]
    assert isinstance(summary, HumanMessage)
    assert "The user asked about a password and a double charge." in str(summary.content)
    assert _unnamed_warnings(caught) == []


@pytest.mark.parametrize("mode", MODES)
def test_with_context_editing_middleware(mode: Mode) -> None:
    triage = Agent(
        "triage",
        [
            AIMessage(
                id="triage-1",
                content=[_thinking("Billing.", "sig-1"), _text("Transferring you.")],
                tool_calls=[_call("transfer_to_billing", "call_to_billing")],
            )
        ],
        [transfer_to_billing],
    )
    context_editing = ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=0, keep=0)])
    billing = Agent(
        "billing",
        [
            AIMessage(
                id="billing-1",
                content=[_thinking("Refund.", "sig-2"), _text("Refunding.")],
                tool_calls=[_call("issue_refund", "call_refund", amount=42)],
            ),
            AIMessage(id="billing-2", content="I refunded the duplicate charge."),
        ],
        [issue_refund, transfer_to_triage],
        before_view=[context_editing],
    )

    parent_messages = _run(_parent(triage, billing), ["I was charged twice for order 42."], mode)

    _check_every_call(billing)
    # Context editing cleared billing's own tool result; the view dropped triage's pair.
    second_call = billing.model.calls[1]
    assert [type(m) for m in second_call[1:]] == [HumanMessage, AIMessage, ToolMessage]
    result = second_call[3]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call_refund"
    assert result.content == "[cleared]"
    # State keeps the original tool result.
    [refund] = [m for m in parent_messages if getattr(m, "tool_call_id", None) == "call_refund"]
    assert refund.content == "Refunded 42."


def test_without_agent_view_other_agents_tool_calls_and_thinking_reach_the_model() -> None:
    """Control: the same graph without the middleware shows both failures."""

    def no_view(agent: Agent) -> Agent:
        graph: Any = create_agent(
            agent.model,
            tools=[transfer_to_billing, transfer_to_triage, issue_refund],
            middleware=cast("list[AgentMiddleware[Any, Any]]", []),
            name=agent.name,
        )
        agent.graph = graph
        return agent

    triage, billing = _back_and_forth()
    _run(_parent(no_view(triage), no_view(billing)), BACK_AND_FORTH_TURNS, "invoke")

    triage_after = triage.model.calls[1]
    assert BILLING_1_THINKING in _thinking_blocks(triage_after)
    assert any(
        isinstance(m, AIMessage) and m.name == "billing" and m.tool_calls for m in triage_after
    )
