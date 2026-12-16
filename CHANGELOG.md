# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0]

### Added

- `StripThinkingMiddleware` and the pure function `strip_thinking`, which remove Anthropic
  `thinking` and `redacted_thinking` blocks from the messages each model call sees.
- Release workflow that publishes to PyPI through trusted publishing when a `v*` tag is
  pushed and the maintainer approves the `pypi` environment.
