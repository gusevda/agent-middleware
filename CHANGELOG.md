# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-17

### Changed

- The README and the docstring of `examples/handoff_graph.py` no longer say the package is
  not on PyPI yet: the README's install section gives `pip install agent-middleware`, and the
  example can be run after `pip install agent-middleware langchain-anthropic`. The README's
  placeholder "Blog post" section is removed. No code changes; this release updates the README
  on the PyPI project page.

## [0.1.0] - 2026-12-17

First public release.

### Added

- `StripThinkingMiddleware` and the pure function `strip_thinking`, which remove every
  thinking block from the messages each model call sees: Anthropic `thinking` and
  `redacted_thinking` blocks, and LangChain's standard `reasoning` block, which
  `langchain_anthropic` sends back to the API as a signed `thinking` block.
- `view_for`, a pure function that returns one agent's agent view of a message history shared
  by several agents: other agents' tool calls and their results are left out and their text
  replies are labelled.
- `AgentViewMiddleware`, which gives each `create_agent` agent in a LangGraph handoff graph
  its agent view on every model call: `view_for`, then `strip_thinking`, plus a system note
  that explains the labels.
- `examples/handoff_graph.py`, a triage and billing handoff graph on Claude that uses
  `AgentViewMiddleware`.
- A README that covers both failures with the real 400 error text, both handoff patterns, the
  agent view rules, a tested XML label example, the "keep reasoning" setup with `drop_block`,
  and prior art.
- Opt-in paid real-model tests on Claude Haiku 5.5, skipped unless `AGENT_MIDDLEWARE_LIVE=1`
  and `ANTHROPIC_API_KEY` are set.
- Release workflow that publishes to PyPI through trusted publishing when a `v*` tag is
  pushed and the maintainer approves the `pypi` environment.

[Unreleased]: https://github.com/gusevda/agent-middleware/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/gusevda/agent-middleware/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/gusevda/agent-middleware/tree/v0.1.0
