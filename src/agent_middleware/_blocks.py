"""Content block types shared by `strip_thinking` and `view_for`."""

from __future__ import annotations

THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning"})
"""Block types that count as thinking.

`thinking` and `redacted_thinking` are Anthropic's own blocks. `reasoning` is LangChain's
standard block; `langchain_anthropic` sends it to the API as a signed `thinking` block when
the message was produced with `output_version="v1"`.
"""
