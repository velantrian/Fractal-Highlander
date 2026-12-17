"""Hardening: hostile __class__ vs provenance-migration uuid gate.

isinstance(raw_uuid, str) in plan_legacy_artifact consulted __class__,
so a hostile property raising KeyboardInterrupt/SystemExit/custom
BaseException escaped the fail-closed plan verbatim with its secret
(probe HOLES=4/10, 2026-12-17). A classification that itself raises is
present-but-unreadable: BLOCKED_INVALID_UUID, never MISSING and never
the raw exception. Honest blank/missing/non-str uuids stay MISSING,
subclass/spoof stay INVALID, honest records still plan READY.
"""
import pytest

from core.provenance_migration import plan_legacy_artifact

SECRET = "SECRET-XYZ"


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
def test_hostile_uuid_class_blocked_invalid_not_leaked(exc):
    plan = plan_legacy_artifact(
        {"uuid": _hostile(exc), "episode_kind": "chat_summary"})
    assert plan["status"] == "BLOCKED_INVALID_UUID"
    assert plan["writes_performed"] is False
    assert SECRET not in repr(plan)


def test_spoofed_and_subclass_uuid_stay_invalid():
    class Spoof:
        @property
        def __class__(self):
            return str

    class SubStr(str):
        pass

    for raw in (Spoof(), SubStr("ep-1")):
        plan = plan_legacy_artifact(
            {"uuid": raw, "episode_kind": "chat_summary"})
        assert plan["status"] == "BLOCKED_INVALID_UUID"


@pytest.mark.parametrize("record", [
    {"episode_kind": "chat_summary"},
    {"uuid": None, "episode_kind": "chat_summary"},
    {"uuid": "   ", "episode_kind": "chat_summary"},
    {"uuid": 123, "episode_kind": "chat_summary"},
])
def test_missing_blank_non_str_uuid_stay_missing(record):
    assert plan_legacy_artifact(record)["status"] == "BLOCKED_MISSING_UUID"


def test_honest_record_still_ready():
    plan = plan_legacy_artifact({
        "uuid": "ep-1", "episode_kind": "chat_summary",
        "content": "hello world", "summarized_turns": ["ep-0"]})
    assert plan["status"] == "READY"
    assert plan["source_ids"] == ["ep-0"]
