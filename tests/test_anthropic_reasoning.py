"""What `langchain_anthropic` sends to the API for a standard `reasoning` block.

No request is sent: the tests build the request body that `ChatAnthropic.invoke` would send,
with a dummy API key.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from agent_middleware import strip_thinking

# A hand-written reply in LangChain's standard (v1) content format, as `ChatAnthropic` with
# `output_version="v1"` records it: the Anthropic signature is in `extras`.
REASONING = {
    "type": "reasoning",
    "reasoning": "The user wants a refund.",
    "extras": {"signature": "sig-a"},
}
TEXT = {"type": "text", "text": "Let me check your order."}
V1_METADATA = {"output_version": "v1", "model_provider": "anthropic"}


def _sent_messages(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    """Return the `messages` of the request body `ChatAnthropic` builds, without sending it."""
    model = ChatAnthropic(
        model_name="claude-sonnet-4-5",
        api_key="not-a-real-key",  # pyright: ignore[reportArgumentType]
        timeout=None,
        stop=None,
    )
    # `_get_request_payload` is the step of `invoke` that builds the request body.
    build_payload = cast(
        "Callable[[list[AnyMessage]], dict[str, Any]]",
        model._get_request_payload,  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
    )
    return cast("list[dict[str, Any]]", build_payload(messages)["messages"])


def _history() -> list[AnyMessage]:
    return [
        HumanMessage("refund please"),
        AIMessage(content=[REASONING, TEXT], response_metadata=V1_METADATA),
        HumanMessage("order 42"),
    ]


def test_reasoning_block_is_sent_as_signed_thinking() -> None:
    sent = _sent_messages(_history())

    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"] == [
        {"type": "thinking", "thinking": "The user wants a refund.", "signature": "sig-a"},
        {"type": "text", "text": "Let me check your order."},
    ]


def test_strip_thinking_keeps_reasoning_out_of_the_request() -> None:
    sent = _sent_messages(strip_thinking(_history()))

    assert sent[1]["content"] == [{"type": "text", "text": "Let me check your order."}]
