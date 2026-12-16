"""Helpers for the paid tests: the thinking model and a recorder of what the model was sent."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from examples import handoff_graph

THINKING_TYPES = {"thinking", "redacted_thinking", "reasoning"}


def thinking_model() -> ChatAnthropic:
    """Claude Haiku 5.5 with adaptive thinking at high effort.

    Haiku 5.5 takes adaptive thinking only (`budget_tokens` is rejected). High effort makes it
    likelier to think on these short turns, and a thinking block in the history is what the
    400 needs. `display: "summarized"` returns readable thinking text, for debugging.
    """
    return ChatAnthropic(
        model_name=handoff_graph.MODEL,
        thinking={"type": "adaptive", "display": "summarized"},
        effort="high",
        timeout=None,
        stop=None,
    )


class RequestRecorder(BaseCallbackHandler):
    """Record the message list of every chat model call: what the model was actually sent.

    Middleware changes the request, not the state, so this is where the agent view shows.
    """

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[list[BaseMessage]] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.requests.extend(list(request) for request in messages)

    def with_system_prefix(self, prefix: str) -> list[list[BaseMessage]]:
        """Return the requests whose system message starts with `prefix`, in order."""
        return [
            request
            for request in self.requests
            if request
            and isinstance(request[0], SystemMessage)
            and request[0].text.startswith(prefix)
        ]


def thinking_blocks(messages: Sequence[BaseMessage]) -> list[Any]:
    """Return every thinking or reasoning content block in `messages`."""
    return [
        block
        for message in messages
        if isinstance(message.content, list)
        for block in message.content
        if isinstance(block, dict) and block.get("type") in THINKING_TYPES
    ]


def tool_calls(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Return every tool call of every `AIMessage` in `messages`, in order."""
    return [
        {"name": call["name"], "id": call["id"], "agent": message.name}
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def tool_call_names(messages: Sequence[BaseMessage]) -> list[str]:
    return [call["name"] for call in tool_calls(messages)]
