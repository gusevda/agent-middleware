"""Free tests for how the paid step-change tests repeat inconclusive runs (`first_conclusive`).

Each attempt here returns a number from a script, so the tests need no model and no key.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from tests.live.support import STEP_CHANGE_ATTEMPTS, first_conclusive


def _scripted(results: list[int]) -> tuple[Callable[[], int], list[int]]:
    """Return an attempt that returns `results` in order, and the list of results it returned."""
    returned: list[int] = []

    def attempt() -> int:
        result = results[len(returned)]
        returned.append(result)
        return result

    return attempt, returned


def _positive(result: int) -> bool:
    return result > 0


def test_a_conclusive_first_attempt_is_not_repeated() -> None:
    attempt, returned = _scripted([1, 2, 3])

    assert first_conclusive(attempt, _positive, attempts=3) == 1
    assert returned == [1]


def test_stops_at_the_first_conclusive_attempt() -> None:
    attempt, returned = _scripted([0, 0, 7, 8])

    assert first_conclusive(attempt, _positive, attempts=4) == 7
    assert returned == [0, 0, 7]


def test_gives_up_after_the_limit_and_returns_the_last_result() -> None:
    attempt, returned = _scripted([0, -1, -2, 5])

    assert first_conclusive(attempt, _positive, attempts=3) == -2
    assert returned == [0, -1, -2]


def test_a_single_attempt_runs_once() -> None:
    attempt, returned = _scripted([0, 5])

    assert first_conclusive(attempt, _positive, attempts=1) == 0
    assert returned == [0]


def test_an_error_from_an_attempt_is_not_retried() -> None:
    calls: list[int] = []

    def attempt() -> int:
        calls.append(1)
        raise AssertionError("wrong tool sequence")

    with pytest.raises(AssertionError, match="wrong tool sequence"):
        first_conclusive(attempt, _positive, attempts=3)
    assert len(calls) == 1


def test_an_error_from_the_check_is_not_retried() -> None:
    attempt, returned = _scripted([0, 1])

    def conclusive(result: int) -> bool:
        raise ValueError("bad check")

    with pytest.raises(ValueError, match="bad check"):
        first_conclusive(attempt, conclusive, attempts=3)
    assert returned == [0]


def test_fewer_than_one_attempt_is_refused() -> None:
    attempt, returned = _scripted([1])

    with pytest.raises(ValueError, match="at least 1"):
        first_conclusive(attempt, _positive, attempts=0)
    assert returned == []


def test_the_step_change_tests_make_more_than_one_attempt() -> None:
    assert STEP_CHANGE_ATTEMPTS > 1
