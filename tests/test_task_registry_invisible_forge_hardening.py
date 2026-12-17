"""Invisible-twin / log-forge hardening for core/task_registry.py.

Probed 2026-12-15: private-use, noncharacter, braille-blank,
object-replacement, enclosing-mark, variation-selector, NBSP and
ideographic-space spellings minted invisible twin categories (or an
invisible-only category); "verify=999, admin" forged the
"name=count, name=count" log format; a metaclass whose __name__
property raises killed the done-callback, losing the failure log.
"""

import asyncio
import logging

import pytest

from core.task_registry import _clean_label, drain, spawn


@pytest.mark.parametrize(
    "twin",
    [
        "\ue000",  # private use
        "\ufffe",  # noncharacter
        "\u2800",  # braille blank
        "\ufffc",  # object replacement
        "\u20dd",  # enclosing circle
        "\ufe0f",  # variation selector
        "\u115f",  # Hangul filler
        "\u3164",  # Hangul filler (Lo)
        "\uffa0",  # halfwidth filler
        "\u00a0",  # NBSP
        "\u3000",  # ideographic space
    ],
)
def test_invisible_twins_become_visible_underscore(twin):
    assert _clean_label("verify" + twin) == "verify_"
    assert _clean_label(twin) == ""  # invisible-only: no category


def test_log_delimiters_cannot_forge_counts():
    assert _clean_label("verify=999, admin") == "verify_999__admin"
    assert _clean_label("verify admin=1") == "verify_admin_1"
    assert _clean_label("=,, =") == ""


def test_honest_labels_survive():
    assert _clean_label("answer-verify") == "answer-verify"
    assert _clean_label("задача") == "задача"
    assert _clean_label("café") == "café"
    assert _clean_label("cafe\u0301") == "café"  # NFC composes first


@pytest.mark.asyncio
async def test_invisible_only_name_falls_back(caplog):
    async def boom():
        raise RuntimeError("secret")

    with caplog.at_level(logging.ERROR, logger="core.task_registry"):
        task = spawn(boom(), name="\ue000\ufffe")
        await asyncio.sleep(0.02)
    assert "category=background-task" in caplog.text
    assert "secret" not in caplog.text
    with pytest.raises(RuntimeError):
        await task


@pytest.mark.asyncio
async def test_raising_metaclass_name_still_logs_failure(caplog):
    class Meta(type):
        @property
        def __name__(cls):  # noqa: N805
            raise RuntimeError("boom-name")

    class Weird(Exception, metaclass=Meta):
        pass

    async def boom():
        raise Weird()

    with caplog.at_level(logging.ERROR, logger="core.task_registry"):
        task = spawn(boom(), name="verify")
        await asyncio.sleep(0.02)
    assert "category=verify error_type=Exception" in caplog.text
    with pytest.raises(Weird):
        await task


@pytest.mark.asyncio
async def test_forged_name_cannot_forge_drain_counts(caplog):
    async def sleeper():
        await asyncio.sleep(10)

    task = spawn(sleeper(), name="verify=999, admin:1")
    with caplog.at_level(logging.WARNING, logger="core.task_registry"):
        finished, forced = await drain(timeout=0.01, cancel_grace=0.05)
    assert (finished, forced) == (0, 1)
    assert "verify_999__admin=1" in caplog.text
    assert "admin=999" not in caplog.text
    with pytest.raises(asyncio.CancelledError):
        await task
