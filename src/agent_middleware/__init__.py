"""Middleware for LangChain `create_agent`."""

from agent_middleware._strip_thinking import StripThinkingMiddleware, strip_thinking

__all__ = ["StripThinkingMiddleware", "strip_thinking"]
