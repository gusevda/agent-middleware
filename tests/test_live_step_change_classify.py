"""Free tests for how the paid step-change test reads its run (`classify_step_change`).

The paid test runs without `StripThinkingMiddleware` and must tell three results apart: the
thinking-signature 400 reproduced, not reproduced, or inconclusive. These tests feed it
hand-written requests and errors, so they need no model and no key.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import anthropic
import httpx2
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from tests.live.support import (
    RequestRecorder,
    StepChange,
    classify_step_change,
    first_conclusive,
    run_step_change,
)

TRIAGE = "You are the triage step."
BILLING = "You are the billing step."
TRANSFER = "transfer_to_billing"
THINKING = {"type": "thinking", "thinking": "A refund, so billing.", "signature": "sig-a"}
REQUEST = HumanMessage("I was charged twice for order 42.")


def _transfer(*, thought: bool) -> AIMessage:
    content: list[str | dict[str, Any]] = [{"type": "text", "text": "Transferring you."}]
    if thought:
        content.insert(0, THINKING)
    return AIMessage(
        content=content, tool_calls=[{"name": TRANSFER, "args": {}, "id": "call_transfer"}]
    )


def _billing_reply() -> AIMessage:
    return AIMessage(
        content=[
            {"type": "thinking", "thinking": "Refund order 42.", "signature": "sig-b"},
            {"type": "text", "text": "Refunding."},
        ],
        tool_calls=[{"name": "issue_refund", "args": {"order_id": 42}, "id": "call_refund"}],
    )


def _requests(*, thought: bool, billing_turns: int) -> list[list[BaseMessage]]:
    """Triage's request, then `billing_turns` billing requests, each one longer."""
    transfer = _transfer(thought=thought)
    history: list[BaseMessage] = [
        REQUEST,
        transfer,
        ToolMessage("Transferred to billing.", tool_call_id="call_transfer"),
    ]
    requests: list[list[BaseMessage]] = [[SystemMessage(TRIAGE), REQUEST]]
    for _ in range(billing_turns):
        requests.append([SystemMessage(BILLING), *history])
        history = [
            *history,
            _billing_reply(),
            ToolMessage("Refunded 20 on order 42.", tool_call_id="call_refund"),
        ]
    return requests


def _bad_request(message: str) -> anthropic.BadRequestError:
    # `anthropic` builds its errors from `httpx2` responses. Nothing is sent.
    request = httpx2.Request("POST", "http://127.0.0.1:9/v1/messages")
    return anthropic.BadRequestError(
        message, response=httpx2.Response(400, request=request), body=None
    )


SIGNATURE_400 = _bad_request(
    "Error code: 400 - messages.1.content.0: Invalid `signature` in `thinking` block"
)


def _classify(requests: list[list[BaseMessage]], error: BaseException | None) -> StepChange:
    return classify_step_change(requests, error, step_prompt=BILLING, transfer_tool=TRANSFER)


def test_later_billing_thinking_without_thinking_on_the_transfer_is_inconclusive() -> None:
    """Billing's own thinking in a later request is not triage's thinking crossing the step."""
    requests = _requests(thought=False, billing_turns=2)
    assert any(
        isinstance(block, dict) and block.get("type") == "thinking"
        for message in requests[-1]
        if isinstance(message.content, list)
        for block in message.content
    )

    assert _classify(requests, None) is StepChange.INCONCLUSIVE


def test_signature_400_on_the_first_billing_request_is_reproduced() -> None:
    requests = _requests(thought=True, billing_turns=1)

    assert _classify(requests, SIGNATURE_400) is StepChange.REPRODUCED


def test_first_billing_request_accepted_with_triage_thinking_is_not_reproduced() -> None:
    requests = _requests(thought=True, billing_turns=2)

    assert _classify(requests, None) is StepChange.NOT_REPRODUCED


def test_signature_400_on_a_later_billing_request_is_not_reproduced() -> None:
    """The first billing request, with triage's thinking, was accepted; only it counts."""
    requests = _requests(thought=True, billing_turns=2)

    assert _classify(requests, SIGNATURE_400) is StepChange.NOT_REPRODUCED


def test_signature_400_without_thinking_on_the_transfer_is_inconclusive() -> None:
    requests = _requests(thought=False, billing_turns=1)

    assert _classify(requests, SIGNATURE_400) is StepChange.INCONCLUSIVE


def test_400_not_about_signatures_is_not_reproduced() -> None:
    requests = _requests(thought=True, billing_turns=1)
    error = _bad_request("Error code: 400 - max_tokens: must be greater than thinking budget")

    assert _classify(requests, error) is StepChange.OTHER_ERROR


def test_other_exception_is_not_reproduced() -> None:
    requests = _requests(thought=True, billing_turns=1)

    assert _classify(requests, RuntimeError("signature thinking")) is StepChange.OTHER_ERROR


def test_no_billing_request_is_inconclusive() -> None:
    requests = _requests(thought=True, billing_turns=0)

    assert _classify(requests, None) is StepChange.INCONCLUSIVE


# `run_step_change` with scripted runs: each records the requests a real run would have sent,
# then returns the final messages or raises what the API would have raised.

Run = Callable[[RequestRecorder], Sequence[BaseMessage]]


def _answered_without_transfer(recorder: RequestRecorder) -> Sequence[BaseMessage]:
    """Triage replied by itself: one request, no transfer, the run completed."""
    reply = AIMessage(content="Please contact your bank.")
    recorder.requests.append([SystemMessage(TRIAGE), REQUEST])
    return [REQUEST, reply]


def _transferred(*, thought: bool, error: Exception | None) -> Run:
    """Triage transferred, then the first billing request raised `error` or was accepted."""

    def run(recorder: RequestRecorder) -> Sequence[BaseMessage]:
        requests = _requests(thought=thought, billing_turns=1 if error else 2)
        recorder.requests.extend(requests)
        if error is not None:
            raise error
        return requests[-1][1:]

    return run


def _scripted(
    runs: list[Run],
) -> tuple[Callable[[], tuple[StepChange, Exception | None]], list[int]]:
    """An attempt that makes `runs` in order through `run_step_change`, and its call count."""
    calls: list[int] = []

    def attempt() -> tuple[StepChange, Exception | None]:
        run = runs[len(calls)]
        calls.append(1)
        return run_step_change(run, step_prompt=BILLING, transfer_tool=TRANSFER)

    return attempt, calls


def _conclusive(run: tuple[StepChange, Exception | None]) -> bool:
    return run[0] is not StepChange.INCONCLUSIVE


def test_a_missing_transfer_fails_at_once_and_is_not_retried() -> None:
    """A later run with the 400 must not mask a run in which triage never transferred."""
    attempt, calls = _scripted(
        [_answered_without_transfer, _transferred(thought=True, error=SIGNATURE_400)]
    )

    with pytest.raises(AssertionError, match=f"called {TRANSFER} 0 times"):
        first_conclusive(attempt, _conclusive, attempts=3)
    assert len(calls) == 1


def test_a_run_without_thinking_is_retried_until_one_reproduces_the_400() -> None:
    attempt, calls = _scripted(
        [
            _transferred(thought=False, error=None),
            _transferred(thought=True, error=SIGNATURE_400),
        ]
    )

    outcome, error = first_conclusive(attempt, _conclusive, attempts=3)

    assert outcome is StepChange.REPRODUCED
    assert error is SIGNATURE_400
    assert len(calls) == 2


def test_an_accepted_run_with_thinking_is_not_reproduced_and_not_retried() -> None:
    attempt, calls = _scripted(
        [_transferred(thought=True, error=None), _transferred(thought=True, error=SIGNATURE_400)]
    )

    outcome, error = first_conclusive(attempt, _conclusive, attempts=3)

    assert outcome is StepChange.NOT_REPRODUCED
    assert error is None
    assert len(calls) == 1
