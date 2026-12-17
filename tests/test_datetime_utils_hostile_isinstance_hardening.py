"""Hardening: hostile __class__ vs datetime_utils classification.

Every isinstance site in core/datetime_utils consulted __class__, so a
hostile property raising KeyboardInterrupt/SystemExit/custom
BaseException escaped normalize_dt / dt_to_iso /
calculate_recency_days verbatim with its secret (probe HOLES=20/24,
2026-12-17), including a to_native() wrapper minting a hostile native.
Classification that itself raises is "not that type": the documented
honest refusal (None / inf), never the raw exception. Honest values
attest exactly as before.
"""
import math
from datetime import datetime, timezone

import pytest

from core.datetime_utils import (
    calculate_recency_days, dt_to_iso, normalize_dt)

SECRET = "SECRET-0748"


class _Custom(BaseException):
    pass


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


@pytest.mark.parametrize(
    "exc", [RuntimeError, KeyboardInterrupt, SystemExit, _Custom])
def test_hostile_value_refused_not_leaked(exc):
    assert normalize_dt(_hostile(exc)) is None
    assert dt_to_iso(_hostile(exc)) is None
    assert calculate_recency_days(_hostile(exc)) == math.inf
    now = datetime.now(timezone.utc)
    assert calculate_recency_days(now, now=_hostile(exc)) == math.inf


@pytest.mark.parametrize(
    "exc", [RuntimeError, KeyboardInterrupt, SystemExit, _Custom])
def test_hostile_to_native_result_refused(exc):
    class Wrapper:
        def to_native(self):
            return _hostile(exc)
    assert normalize_dt(Wrapper()) is None


def test_stateful_class_flips_refused():
    def flipper(seq):
        class F:
            def __init__(self):
                self.n = 0

            @property
            def __class__(self):
                i = min(self.n, len(seq) - 1)
                self.n += 1
                return seq[i]
        return F()

    assert normalize_dt(flipper([str, int])) is None
    assert normalize_dt(flipper([datetime, int])) is None
    assert normalize_dt(flipper([float, str])) is None
    assert normalize_dt(flipper([bool, datetime])) is None


def test_honest_values_unchanged():
    assert normalize_dt("2023-12-01T12:00:00Z") == datetime(
        2023, 12, 1, 12, tzinfo=timezone.utc)
    assert normalize_dt(1700000000) == datetime(
        2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)
    assert normalize_dt(True) is None
    assert dt_to_iso(datetime(2023, 12, 1, 12, tzinfo=timezone.utc)) == \
        "2023-12-01T12:00:00+00:00"
    assert calculate_recency_days(datetime.now(timezone.utc)) < 0.01
