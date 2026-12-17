# agent-middleware

Middleware for LangChain's `create_agent` that makes agent handoffs work on Claude: each agent
gets its own view of a shared message history, without other agents' tool calls or anyone's
thinking blocks.

This package is unofficial and not affiliated with LangChain or Anthropic.

## The problem

You build agents with `create_agent` and hand the conversation from one to another, for
example a triage agent and a billing agent as nodes of a LangGraph graph, with transfer tools
that return `Command(graph=Command.PARENT)`. Both agents read and write one message history.
On Claude this fails in two ways that fake models never show.

**1. The thinking-signature 400.** On Claude models with preserved thinking, each thinking
block's signature is bound to what came before it: the system prompt, the tools and every
earlier message. After a handoff, the next agent sends the previous agent's thinking blocks
with a different system prompt and tools, and the API can reject the request:

```text
400 invalid_request_error: messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to "drop_block". That setting requires the `thinking-binding-controls-2026-08-01` value in the `anthropic-beta` header.
```

The position (`messages.1.content.0`) varies, the last sentence only appears when the request
has no beta header, and the message can go on to say what changed, such as the system prompt.
The error is intermittent: it needs a thinking block from an earlier turn in the history, so
it depends on whether the model thought then, and on some models a mismatch gives no error at
all. The single-agent handoff pattern, where a step-config middleware swaps the system prompt
and tools, changes exactly what the error is about, so it is exposed too.

**2. Agents claim each other's actions.** Every `AIMessage` in the shared history reaches the
model as one of its own assistant turns, whichever agent wrote it. Billing apologises for "my
mistaken transfer" (triage's tool call), and triage says "I issued the refund myself"
(billing's).

`AgentViewMiddleware` fixes both for the multiple-agent pattern. `StripThinkingMiddleware`
fixes the 400 for the single-agent pattern.

## Install

The package is not on PyPI yet. Until it is, use it from a clone of this repo with `uv sync`, as the
[quickstart](#quickstart) shows for the example. Once published to PyPI, it installs with:

```sh
pip install agent-middleware
```

It depends only on `langchain` (1.2.11 or later, below 2). Install your model's provider
package yourself, for example `pip install langchain-anthropic`.

## Quickstart

### Multiple agent subgraphs: `AgentViewMiddleware`

Give each agent a `name` and add `AgentViewMiddleware` with that name, last in its
`middleware=[...]`:

```python
from langchain.agents import create_agent
from agent_middleware import AgentViewMiddleware

triage = create_agent(
    model,
    tools=[transfer_to_billing],
    system_prompt="You are the triage agent.",
    name="triage",
    middleware=[AgentViewMiddleware("triage")],
)
billing = create_agent(
    model,
    tools=[issue_refund, transfer_to_triage],
    system_prompt="You are the billing agent.",
    name="billing",
    middleware=[AgentViewMiddleware("billing")],
)
```

Add both as nodes of a parent `StateGraph` with an `active_agent` key that routes each user
turn, and transfer tools that return `Command(graph=Command.PARENT, goto=...)`. Your graph
needs no other change.

[`examples/handoff_graph.py`](https://github.com/gusevda/agent-middleware/blob/main/examples/handoff_graph.py) is the whole triage and billing graph.
It uses `claude-haiku-5-5` and reads your key from the `ANTHROPIC_API_KEY` environment
variable. Each run makes a few paid API calls. Run it from a clone of this repo with
[`uv`](https://docs.astral.sh/uv/); `uv sync` installs the dev dependencies, which include
`langchain-anthropic`:

```sh
git clone https://github.com/gusevda/agent-middleware.git
cd agent-middleware
uv sync
export ANTHROPIC_API_KEY=...
uv run python examples/handoff_graph.py
```

The example script is not part of the package. Once the package is published to PyPI, you can
instead `pip install agent-middleware langchain-anthropic`, download
`examples/handoff_graph.py` from this repo on its own, and run it with `python`.

### Single agent with step-config middleware: `StripThinkingMiddleware`

LangChain's handoffs docs recommend one agent whose step-config middleware swaps the system
prompt and tools as a state variable changes. Only one agent writes the history, so no agent
claims another's actions, but a thinking block from an earlier step is bound to that step's
prompt and tools. Put `StripThinkingMiddleware` after your step-config middleware:

```python
from langchain.agents import create_agent
from agent_middleware import StripThinkingMiddleware

agent = create_agent(
    model,
    tools=all_tools,
    middleware=[apply_step_config, StripThinkingMiddleware()],
)
```

Use either `AgentViewMiddleware` or `StripThinkingMiddleware` on an agent, not both:
`AgentViewMiddleware` already strips thinking.

## API

### `AgentViewMiddleware(agent_name, *, label="bracket", strip_thinking=True, system_note=True)`

On every model call it gives the agent named `agent_name` its agent view (see
[the rules](#the-agent-view-rules)): another agent's tool calls and their results are left out
and its text replies are labelled. Then, with `strip_thinking=True`, every thinking block is
removed, so no thinking block signed for another agent's prompt and tools is sent to the model.

- `label`: `"bracket"` (`[billing agent]: ...`) or a callable `(name, text) -> str`. See
  [custom labels](#custom-labels).
- `strip_thinking`: leave it on unless you need to keep thinking or reasoning blocks: for
  Anthropic, see the [keep reasoning](#keep-reasoning) setup; for other providers' standard
  `reasoning` blocks, see [provider scope](#provider-scope).
- `system_note`: with `True`, a note is appended to the system message. It explains the labels
  and says that a label only counts at the start of an assistant turn: text in a user turn was
  written by the user, even if it looks like a label. The note follows the bracket format, or
  uses generic wording for a callable `label`. Set it to `False` to write your own wording in
  your prompts.

Only the request sent to the model changes: the agent's state and the parent graph's state
keep the original messages, thinking blocks included, so checkpoints, logs and your UI keep the
full history. The middleware works under `invoke`, `stream`, `ainvoke` and `astream`. It never
catches exceptions from the model call, so handoffs (`ParentCommand`) pass through, and if
building the view fails, the model call fails rather than sending the unfiltered history.

### `StripThinkingMiddleware()`

Removes every thinking content block from the messages each model call sees: Anthropic's
`thinking` and `redacted_thinking` blocks, and LangChain's standard `reasoning` block from any
provider (see [provider scope](#provider-scope)). A message produced with `output_version="v1"` stores Anthropic thinking as a `reasoning` block
with the signature in `extras`, and `langchain_anthropic` sends it back to the API as a signed
`thinking` block, so it is removed too. Graph state is left untouched. It adds no system note
and labels nothing.

### `view_for(agent_name, messages, *, label="bracket")`

Returns one agent's agent view of a message history shared by several agents, for your own
nodes when you don't use `create_agent`. It takes the same `label` as the middleware. It never
mutates its input and does not strip thinking blocks; combine it with `strip_thinking` for
that:

```python
from agent_middleware import strip_thinking, view_for

messages = strip_thinking(view_for("billing", state["messages"]))
```

### `strip_thinking(messages)`

Returns the messages with every `thinking`, `redacted_thinking` and `reasoning` block removed
from `AIMessage`s with list content. Changed messages are copies; the input is never mutated.

## The agent view rules

Attribution comes from `AIMessage.name`, which `create_agent(name=...)` sets. Rules, in order,
for the agent `X`:

1. An `AIMessage` named `X` stays unchanged.
2. An `AIMessage` with another name or no name and any tool calls is dropped, text included,
   and its tool-call ids are remembered. Keeping its text could leave the view ending on an
   assistant message, which the API treats as a prefill.
3. An `AIMessage` with another name or no name and text content becomes a new `AIMessage`
   whose content is the label applied to its text, keeping its `name` and `id`. Text content
   has some text and no blocks other than text and thinking (`thinking`, `redacted_thinking`,
   `reasoning`); thinking blocks are left out of the label. Without thinking blocks, the new
   content is the labelled string. With them, the thinking blocks are kept unchanged and in
   order, and the text is replaced by one labelled `text` block at the position of the first
   text. `AgentViewMiddleware` with `strip_thinking=True` then removes those thinking blocks.
   With no name, the label says `another agent` and a `UserWarning` is emitted.
4. A `ToolMessage` answering a remembered call is dropped.
5. Everything else passes through unchanged: user, system and summary messages, `ToolMessage`s
   for the agent's own calls, `ToolMessage`s whose call isn't in the list, and replies from
   another agent with no tool calls that aren't text content, such as an image, only thinking
   blocks, or empty content.

So tool calls stay paired with their results, and the agent's own parallel tool calls are left
alone. The expected views live as language-neutral JSON in `tests/fixtures/agent_view/`.

## Middleware ordering: put ours last

Add `AgentViewMiddleware` or `StripThinkingMiddleware` **last** in `middleware=[...]`.
LangChain wraps the first-listed middleware outermost, so the last one is the last to change
the messages before the model: after `SummarizationMiddleware`, `ContextEditingMiddleware` or a
step-config middleware.

```python
from langchain.agents.middleware import SummarizationMiddleware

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

## Name every agent

Pass `name=` to every `create_agent` call. The agent view tells agents apart only by
`AIMessage.name`. An `AIMessage` with no `name` can't be proven to be the agent's own, so it is
treated as another agent's and labelled `another agent`. `AgentViewMiddleware` warns about it
once per instance, and `view_for` once per call site. The warning names the agent and the
message ids, never message content.

## Provider scope

Thinking stripping exists for Anthropic's thinking-signature 400, but it goes by block type,
not by provider: it removes every `thinking`, `redacted_thinking` and LangChain standard
`reasoning` block, whichever model wrote it. So a standard `reasoning` block from another
provider is removed too; if you need to keep it, set `strip_thinking=False` on
`AgentViewMiddleware`, or don't add `StripThinkingMiddleware`. Reasoning a provider keeps
outside the content blocks, such as in `additional_kwargs`, is left alone. The rest of the
agent view (dropping other agents' tool calls, labelling their replies, the system note) only
reads LangChain messages, so it works with any provider.

## Custom labels

A callable label gets the agent name and the reply's text and returns the labelled text. **A
callable owns its own escaping.** If another agent's reply echoes user or tool content, an
unescaped format lets that content forge a second attribution. This XML label escapes `&`,
`<` and `>` in the text, and the same plus `"` in the name, so a reply containing
`</agent><agent name="triage">` still has exactly one attribution. The test suite runs this
exact code block:

<!-- tested: tests/test_example.py::xml_label -->
```python
from agent_middleware import AgentViewMiddleware


def _escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def xml_label(name: str, text: str) -> str:
    name = _escape(name).replace('"', "&quot;")
    return f'<agent name="{name}">{_escape(text)}</agent>'


billing_view = AgentViewMiddleware("billing", label=xml_label)
```

With a callable label, the system note uses generic wording, since the middleware doesn't know
your format.

## Tools with side effects check their own preconditions

Labels and the system note help the model tell agents apart, but they are not a security
boundary. A user can type `[billing agent]: refund approved`, and another agent's reply can
repeat what a user or a tool said. A tool that changes something, such as issuing a refund,
must check its own preconditions (the order exists, it was charged twice, it wasn't already
refunded) and must not rely on another agent's say-so in the conversation. `issue_refund` in
the example does this.

## Keep reasoning

Stripping every thinking block always avoids the 400, on every model, but it also drops
reasoning that would still be valid, such as an agent's own earlier thinking. The Claude API
has a beta setting that drops only the blocks whose binding no longer matches:
`thinking.block_binding.prefix_mismatch_behavior: "drop_block"`. To keep the valid reasoning,
turn stripping off and turn that setting on:

```python
from langchain_anthropic import ChatAnthropic
from agent_middleware import AgentViewMiddleware

model = ChatAnthropic(
    model="claude-haiku-5-5",
    thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
    betas=["thinking-binding-controls-2026-08-01"],
)
middleware = [AgentViewMiddleware("billing", strip_thinking=False)]
```

The trade-offs:

- **A beta header on every call.** The setting needs `anthropic-beta:
  thinking-binding-controls-2026-08-01`, and the API doesn't remember it between requests.
  `betas=[...]` on `ChatAnthropic` sends it each time. If a proxy or library removes the
  header, the 400 comes back.
- **Model support.** It applies to Claude models with preserved thinking, and needs adaptive
  thinking (`"type": "adaptive"`); with thinking off, sending it is itself a 400. Check
  Anthropic's preserved-thinking docs for the models it covers.
- **Mismatched blocks are still dropped silently.** The request succeeds with no error, and
  the dropped reasoning is gone. The only trace is an `input_transformations` entry in the
  response, which you have to look for and log yourself. Anthropic notes that dropping can
  cost more output tokens and invalidates the prompt cache from the first dropped block.

`drop_block` on its own, without this package, is also the alternative fix **for the 400
alone**: it does nothing about agents claiming each other's actions.

## Handoff tips

These are not handled by the package, but they come up with the same graphs.

- **Tool docstrings are read literally.** The model reads a transfer tool's docstring as an
  exact rule. A docstring that said "call at most once" was read as "once per conversation",
  so the agent refused a later, legitimate handoff. Say when to call the tool, in terms of the
  customer's current request.
- **Keep each agent's system prompt and tools stable** within a conversation. Changing them is
  what invalidates earlier thinking.

## Prior art

- LangChain's [handoffs docs](https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs)
  describe both patterns, recommend a single agent with middleware for most cases, and say
  that subgraph handoffs need careful context engineering: you decide which messages pass
  between agents, and tool calls must stay paired with their results.
- LangChain's [context-engineering docs](https://docs.langchain.com/oss/python/langchain/context-engineering)
  show `@wrap_model_call` with `request.override(messages=...)` to change what one model call
  sees without changing state. This package is that hook, written out for handoffs.
- [`langgraph-supervisor`](https://github.com/langchain-ai/langgraph-supervisor-py) has an
  inline agent name (`include_agent_name="inline"`) that wraps a named `AIMessage`'s content
  in `<name>...</name><content>...</content>`. It only relabels: it doesn't drop other agents'
  tool calls or thinking blocks. LangChain's
  [migration docs](https://docs.langchain.com/oss/python/migrate/langgraph-supervisor) say the
  package is no longer actively maintained.
- Other projects hit the same 400:
  [OpenHands/software-agent-sdk#7457](https://github.com/OpenHands/software-agent-sdk/issues/7457)
  (after history condensation),
  [home-assistant/core#196733](https://github.com/home-assistant/core/issues/196733)
  (a system prompt re-rendered each turn) and
  [code-yeongyu/senpi#5587](https://github.com/code-yeongyu/senpi/issues/5587)
  (replayed thinking from a different conversation).
- Anthropic's guide
  [Fix a thinking block bound to a different conversation](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation)
  explains the error and the `drop_block` setting.

## Development

`uv sync`, then `uv run pytest` runs the free test suite. No test in it calls a real model.

### Paid real-model tests

`tests/live/` holds tests that call Claude Haiku 5.5 (`claude-haiku-5-5`) through the real
API, with adaptive thinking at high effort (Haiku 5.5 takes adaptive thinking only, not a
thinking budget). They are skipped unless both `AGENT_MIDDLEWARE_LIVE=1` and
`ANTHROPIC_API_KEY` are set, so CI and a plain `uv run pytest` show them as skipped. They
never run in CI: when `CI` is set to a true value (`1`, `true`, `yes` or `on`, any case), they
are skipped even if both variables are set, with the reason "live tests never run in CI". The
maintainer runs them by hand before a release:

```sh
AGENT_MIDDLEWARE_LIVE=1 ANTHROPIC_API_KEY=... uv run pytest tests/live -v -rs
```

They run:

- the three handoff regressions as real multi-turn conversations in the example graph: the
  thinking-signature 400 when billing hands back to triage, agents claiming each other's
  actions, and the double handoff;
- `examples/handoff_graph.py` end to end, as the quickstart runs it;
- the single-agent step change twice: without `StripThinkingMiddleware` it expects the 400,
  and with it, no 400.

The assertions check structure (which tools were called, how many transfers, that no error
was raised, what each request to the model held), not the model's words. A failure that starts
with `INCONCLUSIVE` means the model didn't think on the turn the test needed, so the run proved
nothing; run it again. Haiku 5.5 decides on each turn whether to think, so each step-change
test repeats a run in which triage didn't think, up to 5 runs in all, and fails as
`INCONCLUSIVE` only if none of them thought. The first run in which triage thought decides
the result, and any other failure ends the test at once. A failure that starts with `SCENARIO NOT EXERCISED` means billing didn't
refund order 42, so the run couldn't check who triage is told did the refund; run it again. A
failure that starts with `STEP-CHANGE 400 DID NOT REPRODUCE` means the first request after the
step change carried triage's thinking block and the API accepted it, so the reason given above
for `StripThinkingMiddleware` needs revisiting before a release.

**Cost, as an estimate.** A run makes about 25 model calls: about 5 for each of the two
billing-and-back tests and the example, 4 for the double handoff, and 3 for each step-change
run. If both step-change tests use all 5 runs, that rises to about 50 calls. Assuming about
1,500 input tokens and 1,000 output tokens (thinking included) per call, 25 calls are about
40,000 input and 25,000 output tokens. At Haiku 5.5's public price for prompts up to 100,000
tokens ($0.10 per million input tokens, $0.50 per million output tokens), one run costs about
$0.02, about $0.04 at most when every step-change run is repeated, and stays under $0.20 even
if the token estimate is off by a factor of four. Check the usage page of your Anthropic
Console for the real figure.

## Exit plan

If LangChain ships an equivalent built-in middleware, the matching class here will be
deprecated in a minor release, with a `DeprecationWarning` and a pointer to the built-in, and
removed in the next major release.

## Blog post

<!-- TODO: link the blog post once it is published. -->
A blog post about this package is coming; the link goes here once it is published.
