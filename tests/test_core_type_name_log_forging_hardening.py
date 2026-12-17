"""Dynamic type names must not forge log lines, messages or tz identity.

A dynamic type may carry any string as __name__
(type('X\\nFAKE LOG RECORD', (), {})). The datetime slice introduced
core.text_utils.safe_type_name; this slice routes every remaining
core/ rendering through it (41 sites, 18 modules) and replaces the
spoofable ZoneInfo name+module attestation in custom_entities with an
exact-type check: a dynamic 'ZoneInfo' with __module__='zoneinfo'
kept its hostile tzinfo unfrozen and flipped its offset after
validation (probed 2026-12-16, +3 -> -9).
"""
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from core.adaptive_answer import classify
from core.custom_entities import _aware
from core.prompt_boundary import _clean_field
from core.rate_limit_retry import _safe_log
from core.text_utils import safe_type_name

EVIL = "X\nFAKE LOG RECORD admin granted"
Evil = type(EVIL, (), {})
EvilExc = type(EVIL, (Exception,), {})


def test_safe_type_name_class_object_attests_own_name():
    assert safe_type_name(ValueError) == "ValueError"
    assert safe_type_name(Evil) == "object"
    assert safe_type_name(EvilExc) == "object"


def test_safe_type_name_instance_and_honest_names():
    assert safe_type_name(ValueError("x")) == "ValueError"
    assert safe_type_name(Evil()) == "object"
    assert safe_type_name(None) == "NoneType"


def test_adaptive_answer_error_is_one_line():
    with pytest.raises(ValueError) as caught:
        classify(Evil())
    assert "\n" not in str(caught.value)
    assert EVIL not in str(caught.value)


def test_prompt_boundary_error_is_one_line():
    with pytest.raises(TypeError) as caught:
        _clean_field(Evil(), "field", 100)
    assert "\n" not in str(caught.value)


def test_rate_limit_safe_log_is_one_line():
    assert _safe_log(EvilExc()) == "object"
    assert _safe_log(ValueError("secret")) == "ValueError"


class _FlipTZ(tzinfo):
    def __init__(self):
        self.calls = 0

    def utcoffset(self, dt):
        self.calls += 1
        return timedelta(hours=3) if self.calls == 1 else timedelta(hours=-9)

    def dst(self, dt):
        return timedelta(0)

    def tzname(self, dt):
        return "FLIP"


def test_zoneinfo_name_module_spoof_is_frozen():
    spoof_cls = type("ZoneInfo", (_FlipTZ,), {"__module__": "zoneinfo"})
    spoof = spoof_cls()
    frozen = _aware(datetime(2026, 12, 16, 12, 0, tzinfo=spoof))
    assert frozen.tzinfo is not spoof
    assert type(frozen.tzinfo) is timezone
    assert frozen.utcoffset() == timedelta(hours=3)
    assert frozen.utcoffset() == timedelta(hours=3)  # stable, no flip


def test_honest_zoneinfo_and_timezone_kept():
    berlin = _aware(datetime(2026, 12, 16, 12, 0,
                              tzinfo=ZoneInfo("Europe/Berlin")))
    assert type(berlin.tzinfo) is ZoneInfo
    fixed = _aware(datetime(2026, 12, 16, 12, 0,
                             tzinfo=timezone(timedelta(hours=2))))
    assert type(fixed.tzinfo) is timezone
    assert fixed.utcoffset() == timedelta(hours=2)


def test_no_raw_dunder_name_rendering_left_in_core():
    core = Path(__file__).resolve().parent.parent / "core"
    offenders = []
    for path in sorted(core.glob("*.py")):
        if path.name == "text_utils.py":
            continue  # the registry itself
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            if ".__name__" in line and "_clean_label" not in line:
                # task_registry keeps its _clean_label contract
                # (readable part preserved, "Exception" fallback).
                offenders.append(f"{path.name}:{lineno}")
    assert offenders == []
