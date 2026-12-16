# agent-middleware

Middleware for LangChain's `create_agent`. This package is unofficial and not affiliated with
LangChain or Anthropic.

## Install

```sh
pip install agent-middleware
```

## StripThinkingMiddleware

Removes every Anthropic `thinking` and `redacted_thinking` content block from the messages
each model call sees. Graph state is left untouched, so checkpoints and logs keep the full
history.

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
