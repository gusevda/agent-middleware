"""Helpers for the paid tests: the thinking model and a recorder of what the model was sent."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any, TypeVar
from uuid import UUID

import anthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from examples import handoff_graph

THINKING_TYPES = {"thinking", "redacted_thinking", "reasoning"}

STEP_CHANGE_ATTEMPTS = 5
"""How many runs a step-change test makes at most before it fails as inconclusive.

Haiku 5.5 decides on each turn whether to think, and a step-change run shows something only
when triage thought before it transferred.
"""

T = TypeVar("T")


def first_conclusive(
    attempt: Callable[[], T], conclusive: Callable[[T], bool], *, attempts: int
) -> T:
    """Call `attempt` until `conclusive` accepts its result, at most `attempts` times.

    Return the first conclusive result, or the last result when none was. Only an inconclusive
    result is retried: an error raised by `attempt` or `conclusive` propagates at once.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    result = attempt()
    for _ in range(attempts - 1):
        if conclusive(result):
            return result
        result = attempt()
    return result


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


class StepChange(Enum):
    """What a step-change run without `StripThinkingMiddleware` showed."""

    REPRODUCED = "reproduced"
    """The first request after the step change carried triage's thinking and got the 400."""
    NOT_REPRODUCED = "not reproduced"
    """The first request after the step change carried triage's thinking and was accepted."""
    INCONCLUSIVE = "inconclusive"
    """Triage's thinking did not reach the first request after the step change."""
    OTHER_ERROR = "other error"
    """The run raised something other than the thinking-signature 400."""


def is_signature_400(error: BaseException) -> bool:
    """Return whether `error` is the API's 400 about a thinking block's signature."""
    if not isinstance(error, anthropic.BadRequestError) or error.status_code != 400:
        return False
    text = str(error).lower()
    return "signature" in text and "thinking" in text


def classify_step_change(
    requests: Sequence[Sequence[BaseMessage]],
    error: BaseException | None,
    *,
    step_prompt: str,
    transfer_tool: str,
) -> StepChange:
    """Classify a step-change run from the requests sent to the model and what it raised.

    Only the first request after the step change counts: the first one whose system message
    starts with `step_prompt`. It must hold triage's message calling `transfer_tool` with a
    thinking block in it, or the run is inconclusive; a later request with thinking (the new
    step's own) shows nothing about thinking crossing the step boundary. A run that raises
    stops at the request it was sending, the last one recorded, so the 400 counts only when
    that is the first request after the step change. Any error other than the
    thinking-signature 400 is `OTHER_ERROR`, for the caller to re-raise.
    """
    if error is not None and not is_signature_400(error):
        return StepChange.OTHER_ERROR
    first = next(
        (
            index
            for index, request in enumerate(requests)
            if request
            and isinstance(request[0], SystemMessage)
            and request[0].text.startswith(step_prompt)
        ),
        None,
    )
    if first is None:
        return StepChange.INCONCLUSIVE
    transfers = [m for m in requests[first] if transfer_tool in tool_call_names([m])]
    if not transfers or not thinking_blocks(transfers[-1:]):
        return StepChange.INCONCLUSIVE
    if error is not None and first == len(requests) - 1:
        return StepChange.REPRODUCED
    return StepChange.NOT_REPRODUCED


def run_step_change(
    run: Callable[[RequestRecorder], Sequence[BaseMessage]],
    *,
    step_prompt: str,
    transfer_tool: str,
) -> tuple[StepChange, Exception | None]:
    """Make one step-change run without `StripThinkingMiddleware` and classify it.

    `run` gets a recorder for the model calls and returns the final messages. A run that
    completes must have called `transfer_tool` exactly once, or this fails an assertion at
    once: a missing transfer is a wrong tool sequence, not an inconclusive run, so it must
    never be repeated. An error raised by `run` is caught and classified with the requests.
    """
    recorder = RequestRecorder()
    error: Exception | None = None
    try:
        messages = run(recorder)
    except Exception as raised:
        error = raised  # Classified below; the caller re-raises anything but the 400.
    else:
        transfers = tool_call_names(messages).count(transfer_tool)
        assert transfers == 1, f"triage called {transfer_tool} {transfers} times, not once"
    outcome = classify_step_change(
        recorder.requests, error, step_prompt=step_prompt, transfer_tool=transfer_tool
    )
    return outcome, error
