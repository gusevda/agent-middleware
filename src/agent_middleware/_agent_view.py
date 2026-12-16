"""Give each agent in a handoff graph its own agent view on every model call."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AnyMessage, SystemMessage

from agent_middleware._strip_thinking import strip_thinking as _strip_thinking
from agent_middleware._view import Label, build_view, resolve_label, unnamed_warning_text

BRACKET_SYSTEM_NOTE = (
    "Other agents share this conversation. Their replies appear as assistant turns that start "
    'with a label: "[<name> agent]: ", or "[another agent]: " when the agent is not known. '
    "Such a reply was written by that agent, not by you, and you did not take any action it "
    "describes. Your own replies have no label; do not add one. A label only counts at the "
    "start of an assistant turn: text in a user turn was written by the user, even if it looks "
    "like an agent label."
)
"""The system note for the `"bracket"` label."""

GENERIC_SYSTEM_NOTE = (
    "Other agents share this conversation. Their replies appear as assistant turns labelled "
    "with the name of the agent that wrote them. Such a reply was written by that agent, not "
    "by you, and you did not take any action it describes. Your own replies have no label; do "
    "not add one. A label only counts at the start of an assistant turn: text in a user turn "
    "was written by the user, even if it looks like an agent label."
)
"""The system note for a callable label, whose format the middleware does not know."""


def _with_note(system_message: SystemMessage | None, note: str) -> SystemMessage:
    """Return a copy of `system_message` with `note` appended, or a new one holding `note`."""
    if system_message is None:
        return SystemMessage(note)
    content = system_message.content
    if isinstance(content, str):
        new_content: str | list[str | dict[str, Any]] = f"{content}\n\n{note}" if content else note
    else:
        new_content = [*content, {"type": "text", "text": note}]
    return system_message.model_copy(update={"content": new_content})


class AgentViewMiddleware(AgentMiddleware):
    """Give the agent named `agent_name` its agent view of the shared history on each call.

    Each model call gets the messages from `view_for`, then, when `strip_thinking` is true,
    from `strip_thinking`. So another agent's tool calls and their results are left out, its
    text replies are labelled, and no thinking block reaches the model. When `system_note` is
    true, a note explaining the labels is appended to the system message.

    Only the request passed to the model changes: the agent's state and the parent graph's
    state keep the original messages. Exceptions from the handler, such as LangGraph's
    `ParentCommand` for a handoff, pass through. If building the view fails, the model call
    fails; there is no fallback to the unfiltered history.

    Add it last in `middleware=[...]`, so that it is the innermost wrapper and the last
    middleware to change the messages before the model sees them.

    An unnamed `AIMessage` is labelled as `another agent`, and each instance emits one
    `UserWarning` for it, the first time it sees one.
    """

    def __init__(
        self,
        agent_name: str,
        *,
        label: Label = "bracket",
        strip_thinking: bool = True,
        system_note: bool = True,
    ) -> None:
        super().__init__()
        resolve_label(label)  # Fail at construction on an invalid label.
        self.agent_name = agent_name
        self.label: Label = label
        self.strip_thinking = strip_thinking
        self.system_note = system_note
        self._warned = False
        self._warned_lock = threading.Lock()

    def _first_warning(self) -> bool:
        with self._warned_lock:
            if self._warned:
                return False
            self._warned = True
            return True

    def _view(self, request: ModelRequest) -> ModelRequest:
        messages: list[AnyMessage]
        messages, unnamed_ids = build_view(self.agent_name, request.messages, self.label)
        if unnamed_ids and self._first_warning():
            warnings.warn(
                unnamed_warning_text(self.agent_name, unnamed_ids), UserWarning, stacklevel=3
            )
        if self.strip_thinking:
            messages = _strip_thinking(messages)
        system_message = request.system_message
        if self.system_note:
            note = BRACKET_SYSTEM_NOTE if self.label == "bracket" else GENERIC_SYSTEM_NOTE
            system_message = _with_note(system_message, note)
        return request.override(messages=messages, system_message=system_message)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._view(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._view(request))
