"""Datetime logger surface: hostile logger cannot mask a refusal.

Probed 2026-12-17 (HOLES=21/21): every logger.warning in
core.datetime_utils was unguarded. A hostile or broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException(secret) escaped
verbatim from the fail-closed paths -- "refused -> None" became the
logger's own exception, secret included. Same hostile-logger class as
core.llm / core.authorship. The honest logger must still be called,
and a valid timestamp must still attest under a hostile logger.
"""
import ast
import asyncio
import math
import pathlib
from datetime import datetime, timezone

import pytest

from core import datetime_utils as du

SECRET = "SECRET-LOGGER-DATETIME"


class Boom(BaseException):
    pass


class EvilLogger:
    def __init__(self, exc):
        self.exc = exc

    def warning(self, *args, **kwargs):
        raise self.exc


class EvilAttrLogger:
    """Even resolving the level attribute raises."""

    def __getattr__(self, name):
        raise Boom(SECRET)


EXCS = [KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
        asyncio.CancelledError(SECRET), RuntimeError(SECRET)]

REFUSALS = [
    lambda: du.normalize_dt(True),
    lambda: du.normalize_dt("2023-12-01X12:00:00"),
    lambda: du.normalize_dt(object()),
    lambda: du.normalize_dt("2023-01-01T00:00:00" + "x" * 200),
    lambda: du.normalize_dt(float("nan")),
    lambda: du.normalize_dt("2023-01-01T00:00:00-00:00"),
    lambda: du.dt_to_iso("2023-01-01"),
]


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("refuse", REFUSALS)
def test_hostile_logger_cannot_mask_refusal(monkeypatch, exc, refuse):
    monkeypatch.setattr(du, "logger", EvilLogger(exc))
    assert refuse() is None


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_logger_cannot_mask_recency_refusal(monkeypatch, exc):
    monkeypatch.setattr(du, "logger", EvilLogger(exc))
    result = du.calculate_recency_days(
        datetime(2023, 1, 1, tzinfo=timezone.utc), now="x")
    assert math.isinf(result)


def test_hostile_logger_attribute_access(monkeypatch):
    monkeypatch.setattr(du, "logger", EvilAttrLogger())
    assert du.normalize_dt(True) is None


def test_valid_timestamp_still_attests_under_hostile_logger(monkeypatch):
    monkeypatch.setattr(du, "logger", EvilLogger(Boom(SECRET)))
    result = du.normalize_dt("2023-01-01T12:00:00+00:00")
    assert result == datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc)


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def warning(self, *args, **kwargs):
            calls.append(args)

    monkeypatch.setattr(du, "logger", Honest())
    assert du.normalize_dt(True) is None
    assert calls and "bool" in calls[0][0]


def test_no_raw_logger_calls_outside_safe_log():
    source = pathlib.Path(du.__file__).read_text()
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_safe_log":
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) \
                    and node.func.value.id == "logger":
                offenders.append(node.lineno)
    # The getattr(logger, level) inside _safe_log is the one allowed
    # surface; any direct logger.<level>(...) call is a regression.
    assert offenders == []
