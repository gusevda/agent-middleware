# agent-middleware

Middleware for LangChain's `create_agent`. This package is unofficial and not affiliated with
LangChain or Anthropic.

## Install

```sh
pip install agent-middleware
```

## AgentViewMiddleware

`AgentViewMiddleware(agent_name, *, label="bracket", strip_thinking=True, system_note=True)`
is for a LangGraph handoff graph: `create_agent` agents as nodes of a parent `StateGraph`,
sharing one message history, with transfer tools that return `Command(graph=Command.PARENT)`.
On every model call it gives the agent its agent view (see `view_for` below): another agent's
tool calls and their results are left out and its text replies are labelled, so an agent does
not take credit or blame for another agent's actions. Then, with `strip_thinking=True`, every
thinking block is removed, so no thinking block signed for another agent's prompt and tools is
sent to the model.

With `system_note=True` it appends a note to the system message that explains the labels and
says that a label only counts at the start of an assistant turn: text in a user turn was
written by the user, even if it looks like a label. The note follows the bracket format, or
uses generic wording for a callable `label`.

Give each agent a `name` and add the middleware **last** in its `middleware=[...]`. LangChain
wraps the first-listed middleware outermost, so the last one is the last to change the
messages before the model, after `SummarizationMiddleware` or `ContextEditingMiddleware`:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from agent_middleware import AgentViewMiddleware

billing = create_agent(
    model,
    tools=[issue_refund, transfer_to_triage],
    system_prompt="You are the billing agent.",
    name="billing",
    middleware=[
        SummarizationMiddleware(model, trigger=("messages", 50)),
        AgentViewMiddleware("billing"),
    ],
)
```

Only the request sent to the model changes: the agent's state and the parent graph's state
keep the original messages, thinking blocks included. The middleware never catches exceptions
from the model call, so handoffs (`ParentCommand`) pass through, and if building the view
fails, the model call fails rather than sending the unfiltered history. An `AIMessage` with no
`name` is labelled `another agent`, and each middleware instance warns about it once. Use
either `AgentViewMiddleware` or `StripThinkingMiddleware` on an agent, not both.

## StripThinkingMiddleware

Removes every thinking content block from the messages each model call sees: Anthropic's
`thinking` and `redacted_thinking` blocks, and LangChain's standard `reasoning` block. A
message produced with `output_version="v1"` stores Anthropic thinking as a `reasoning` block
with the signature in `extras`, and `langchain_anthropic` sends it back to the API as a signed
`thinking` block, so it is removed too. Graph state is left untouched, so checkpoints and logs
keep the full history.

Use it with the single-agent handoff pattern, where a step-config middleware swaps the system
prompt and tools: a thinking block from an earlier step is bound to that step's prompt and
tools, so it should not be sent again. Put `StripThinkingMiddleware` after your step-config
middleware:

```python
from langchain.agents import create_agent
from agent_middleware import StripThinkingMiddleware

agent = create_agent(
    model,
    tools=all_tools,
    middleware=[apply_step_config, StripThinkingMiddleware()],
)
```

The pure function `strip_thinking(messages)` does the same to any message list and returns
copies, never mutating its input.

## view_for

`view_for(agent_name, messages, *, label="bracket")` returns one agent's **agent view** of a
message history shared by several agents, for example in a LangGraph handoff graph. Call it
in your own nodes before calling a model. Attribution comes from `AIMessage.name`, which
`create_agent(name=...)` sets. Rules, in order, for the agent `X`:

1. An `AIMessage` named `X` stays unchanged.
2. An `AIMessage` with another name or no name and any tool calls is dropped, text included,
   and its tool-call ids are remembered.
3. An `AIMessage` with another name or no name and text content becomes a new `AIMessage`
   whose content is the label applied to its text, keeping its `name` and `id`. Text content
   has some text and no blocks other than text and thinking (`thinking`, `redacted_thinking`,
   `reasoning`); thinking blocks are left out of the label. Without thinking blocks, the new
   content is the labelled string. With them, the thinking blocks are kept unchanged and in
   order, and the text is replaced by one labelled `text` block at the position of the first
   text. With no name, the label says `another agent` and a `UserWarning` is emitted at most
   once per call site.
4. A `ToolMessage` answering a remembered call is dropped.
5. Everything else passes through unchanged: user, system and summary messages, `ToolMessage`s
   for the agent's own calls, `ToolMessage`s whose call isn't in the list, and replies from
   another agent with no tool calls that aren't text content, such as an image, only thinking
   blocks, or empty content.

`label` is `"bracket"` (`[billing agent]: ...`) or a callable `(name, text) -> str`. A callable
owns its own escaping. `view_for` never mutates its input and does not strip thinking blocks;
combine it with `strip_thinking` for that:

```python
from agent_middleware import strip_thinking, view_for

messages = strip_thinking(view_for("billing", state["messages"]))
```

The expected views live as language-neutral JSON in `tests/fixtures/agent_view/`.
