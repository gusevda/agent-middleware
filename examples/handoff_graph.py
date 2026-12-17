"""A triage <-> billing handoff graph that uses `AgentViewMiddleware`.

Two `create_agent` agents, triage and billing, are nodes of a parent `StateGraph`. They share
the parent's message history, the parent routes each user turn to `active_agent`, and the
transfer tools hand off with `Command(graph=Command.PARENT)`. Each agent has
`AgentViewMiddleware` last in its middleware list, so neither sees the other's tool calls or
thinking blocks, and the other agent's replies reach it labelled.

It needs an Anthropic API key, and each run makes a few paid API calls. This script is not
part of the package: download this file on its own, install the package and the provider from
PyPI, and run it with `python`:

    pip install agent-middleware langchain-anthropic
    export ANTHROPIC_API_KEY=...
    python handoff_graph.py

To work on the repo instead, run it from a clone. `uv sync` installs the dev dependencies,
which include `langchain-anthropic`:

    git clone https://github.com/gusevda/agent-middleware.git
    cd agent-middleware
    uv sync
    export ANTHROPIC_API_KEY=...
    uv run python examples/handoff_graph.py
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any, cast

# The library's own signature mentions an unparameterized generic, which strict mode reports.
from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain.agents.middleware import AgentState
from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph  # pyright: ignore[reportMissingTypeStubs]
from langgraph.types import Command
from typing_extensions import NotRequired

from agent_middleware import AgentViewMiddleware

MODEL = "claude-haiku-5-5"
"""The Claude model both agents use. It has preserved thinking, so it can hit the 400."""

TURNS = ["I was charged twice for order 42.", "Thanks. How do I reset my password?"]
"""The user turns `main` sends: a handoff to billing, then a handoff back to triage."""


class HandoffState(AgentState[Any]):
    """The parent graph's state: the shared messages and the agent for the next user turn."""

    active_agent: NotRequired[str]


def _transfer(to: str, runtime: ToolRuntime[None, AgentState[Any]]) -> Command[Any]:
    """Hand off to `to`, carrying the agent's messages and the tool result to the parent."""
    messages = list(cast("Sequence[AnyMessage]", runtime.state["messages"]))
    result = ToolMessage(f"Transferred to {to}.", tool_call_id=runtime.tool_call_id)
    return Command(
        graph=Command.PARENT,
        goto=to,
        update={"messages": [*messages, result], "active_agent": to},
    )


@tool
def transfer_to_billing(runtime: ToolRuntime[None, AgentState[Any]]) -> Command[Any]:
    """Transfer the customer to the billing agent, who handles charges and refunds.

    Call this when the customer's current request is about a charge, a refund or an invoice.
    """
    return _transfer("billing", runtime)


@tool
def transfer_to_triage(runtime: ToolRuntime[None, AgentState[Any]]) -> Command[Any]:
    """Transfer the customer to the triage agent, who handles everything except billing.

    Call this when the customer's current request is not about a charge, a refund or an
    invoice.
    """
    return _transfer("triage", runtime)


CHARGES: dict[int, list[int]] = {42: [30, 30], 43: [15]}
"""A made-up ledger: the charges on each order."""

REFUNDED: set[int] = set()
"""Orders already refunded in this process."""


@tool
def issue_refund(order_id: int) -> str:
    """Refund the duplicate charge on an order that was charged twice."""
    # A tool with side effects checks its own preconditions. It does not trust the
    # conversation, which may hold another agent's or the user's claim that a refund is due.
    charges = CHARGES.get(order_id)
    if charges is None:
        return f"No order {order_id}."
    if len(charges) < 2:
        return f"Order {order_id} was charged once. Nothing to refund."
    if order_id in REFUNDED:
        return f"Order {order_id} was already refunded."
    REFUNDED.add(order_id)
    return f"Refunded {charges[-1]} on order {order_id}."


def default_model() -> BaseChatModel:
    """Return the Claude model. `ChatAnthropic` reads the key from `ANTHROPIC_API_KEY`.

    Building it makes no API call, so this works without a key; only invoking it needs one.
    """
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model_name=MODEL, timeout=None, stop=None)


def build_graph(model: BaseChatModel | None = None) -> Any:
    """Build and compile the handoff graph, with `model` for both agents.

    `model` defaults to `default_model()`. Tests pass a scripted fake model instead.
    """
    model = default_model() if model is None else model
    triage: Any = create_agent(
        model,
        tools=[transfer_to_billing],
        system_prompt=(
            "You are the triage agent of a support team. Answer general questions, such as "
            "account and password questions, yourself."
        ),
        name="triage",
        middleware=[AgentViewMiddleware("triage")],
    )
    billing: Any = create_agent(
        model,
        tools=[issue_refund, transfer_to_triage],
        system_prompt=(
            "You are the billing agent of a support team. You handle charges and refunds."
        ),
        name="billing",
        middleware=[AgentViewMiddleware("billing")],
    )

    builder: Any = StateGraph(HandoffState)
    builder.add_node("triage", triage, destinations=("billing",))
    builder.add_node("billing", billing, destinations=("triage",))

    def route(state: dict[str, Any]) -> str:
        return str(state.get("active_agent", "triage"))

    builder.add_conditional_edges(START, route, ["triage", "billing"])
    builder.add_edge("triage", END)
    builder.add_edge("billing", END)
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY to run this example.")
    graph = build_graph()
    config: RunnableConfig = {"configurable": {"thread_id": "example"}}
    for text in TURNS:
        print(f"user: {text}")
        result = graph.invoke({"messages": [HumanMessage(text)]}, config)
        reply = cast("list[AnyMessage]", result["messages"])[-1]
        print(f"{reply.name}: {reply.text}")


if __name__ == "__main__":
    main()
