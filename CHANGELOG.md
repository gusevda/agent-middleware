# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `AgentViewMiddleware`, which gives each `create_agent` agent in a LangGraph handoff graph
  its agent view on every model call: `view_for`, then `strip_thinking`, plus a system note
  that explains the labels.
- `examples/handoff_graph.py`, a triage and billing handoff graph on Claude that uses
  `AgentViewMiddleware`.
- A README that covers both failures with the real 400 error text, both handoff patterns, the
  agent view rules, a tested XML label example, the "keep reasoning" setup with `drop_block`,
  and prior art.

## [0.1.0]

### Added

- `StripThinkingMiddleware` and the pure function `strip_thinking`, which remove Anthropic
  `thinking` and `redacted_thinking` blocks from the messages each model call sees.
- Release workflow that publishes to PyPI through trusted publishing when a `v*` tag is
  pushed and the maintainer approves the `pypi` environment.
