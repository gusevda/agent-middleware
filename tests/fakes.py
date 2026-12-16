"""Test helpers: a fake chat model that records what it receives."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field


class RecordingFakeModel(GenericFakeChatModel):
    """A scripted fake model that records every message list and tool set it receives.

    `bind_tools` returns the model itself, so `create_agent` can bind tools to it. The tool
    names bound before each model call are recorded with that call.
    """

    calls: list[list[BaseMessage]] = Field(default_factory=list[list[BaseMessage]])
    tool_names: list[list[str]] = Field(default_factory=list[list[str]])
    bound_tool_names: list[str] = Field(default_factory=list[str])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.bound_tool_names = [tool.name for tool in tools if isinstance(tool, BaseTool)]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        self.tool_names.append(self.bound_tool_names)
        self.bound_tool_names = []
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
