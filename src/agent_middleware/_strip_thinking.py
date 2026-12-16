"""Remove Anthropic thinking blocks from the messages a model call sees."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage

from agent_middleware._blocks import THINKING_BLOCK_TYPES


def _is_thinking_block(block: object) -> bool:
    if not isinstance(block, dict):
        return False
    block_type = cast("dict[str, Any]", block).get("type")
    return isinstance(block_type, str) and block_type in THINKING_BLOCK_TYPES


def strip_thinking(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Return the messages with every thinking block removed.

    Thinking blocks are `thinking`, `redacted_thinking` and LangChain's standard `reasoning`
    block, which `langchain_anthropic` sends to the API as a signed `thinking` block.

    Only `AIMessage`s with list content are changed. Each changed message is a copy; the
    input messages and their content lists are never mutated.
    """
    result: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and isinstance(message.content, list):
            blocks = message.content
            kept = [block for block in blocks if not _is_thinking_block(block)]
            if len(kept) != len(blocks):
                message = message.model_copy(update={"content": kept})
        result.append(message)
    return result


class StripThinkingMiddleware(AgentMiddleware):
    """Strip Anthropic thinking blocks from every model call's messages.

    The agent's state is left untouched: only the request passed to the model changes. Add it
    after any middleware that swaps the system prompt or tools, so that thinking blocks bound
    to an earlier prompt and tool set are never sent again.
    """

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(request.override(messages=strip_thinking(request.messages)))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(request.override(messages=strip_thinking(request.messages)))
