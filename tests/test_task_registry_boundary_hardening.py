"""task_registry boundary: subclass forgery, log forging, timeout honesty."""

import asyncio
import logging
import time
from collections.abc import Coroutine

import pytest

from core import task_registry
from core.task_registry import _clean_label, _validate_seconds, drain, spawn


class EvilSliceStr(str):
    def __getitem__(self, key):
        return "A" * 2_000_000 + "\nFORGED"


class EvilIterStr(str):
    def __getitem__(self, key):
        return self

    def __iter__(self):
        for _ in range(3_000_000):
            yield "B"


def test_clean_label_uses_real_characters_not_subclass_slice():
    assert _clean_label(EvilSliceStr("real-name")) == "real-name"


def test_clean_label_bounded_despite_endless_subclass_iter():
    started = time.perf_counter()
    assert _clean_label(EvilIterStr("ok")) == "ok"
    assert time.perf_counter() - started < 0.5


def test_clean_label_mixed_script_cannot_spoof_category():
    # Cyrillic а inside a Latin word renders as the real category.
    assert _clean_label("t\u0430sk") == "t_sk"
    # Pure single-script names survive, including pure Cyrillic.
    assert _clean_label("задача") == "задача"
    assert _clean_label("task") == "task"


def test_clean_label_nfc_twin_collapses():
    assert _clean_label("cafe\u0301") == _clean_label("caf\u00e9") == "caf\u00e9"


def test_validate_seconds_huge_int_is_value_error_not_overflow():
    with pytest.raises(ValueError):
        _validate_seconds("timeout", 10**400)


def test_validate_seconds_lying_numeric_subclasses_refused():
    class EvilInt(int):
        def __float__(self):
            return 1.0

    class EvilFloat(float):
        def __float__(self):
            return 1.0

    with pytest.raises(TypeError):
        _validate_seconds("timeout", EvilInt(10**9))
    with pytest.raises(TypeError):
        _validate_seconds("timeout", EvilFloat(99999.0))
    with pytest.raises(TypeError):
        _validate_seconds("timeout", True)
    assert _validate_seconds("timeout", 5) == 5.0
    assert _validate_seconds("timeout", 0.5) == 0.5


@pytest.mark.asyncio
async def test_error_type_name_cannot_forge_log_line(caplog):
    class Boom(Exception):
        pass

    Boom.__name__ = "Boom\nFORGED-LOG-LINE category=admin"

    async def fail():
        raise Boom("x")

    with caplog.at_level(logging.ERROR, logger="core.task_registry"):
        spawn(fail(), name="probe-fail")
        await asyncio.sleep(0.05)
    assert "FORGED-LOG-LINE category=admin" not in caplog.text
    assert "\nFORGED" not in caplog.text
    assert "error_type=Boom_FORGED" in caplog.text


@pytest.mark.asyncio
async def test_hostile_close_cannot_mask_spawn_failure():
    class Fake(Coroutine):
        def __await__(self):
            yield

        def send(self, value):
            pass

        def throw(self, *args):
            pass

        def close(self):
            raise KeyboardInterrupt("mask")

    with pytest.raises(TypeError):
        spawn(Fake(), name="fake")


@pytest.mark.asyncio
async def test_spawn_evil_name_bounded_and_drain_honest():
    async def quick():
        return 1

    task = spawn(quick(), name=EvilSliceStr("quick"))
    assert task.get_name() == "quick"
    assert await drain(timeout=2) == (1, 0)
    assert task_registry.pending_count() == 0
