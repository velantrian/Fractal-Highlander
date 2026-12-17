"""Visible-base hardening for core/task_registry.py.

Probed 2026-12-15: invisible glyphs were already refused, but a
punctuation-only label ("...", "---", "***", "///") still attested a
phantom log category a reader cannot name (the fallback comment
claimed otherwise), a punctuation head before the ":" identifier
suffix did the same, and Mc-class viramas (U+A9C0 and kin, which
render as nothing alone) minted invisible twin categories.
"""

import asyncio
import logging

import pytest

from core.task_registry import _category, _clean_label, _sanitize_name, spawn


@pytest.mark.parametrize(
    "phantom", ["...", "---", "***", "///", "___", "-.-", "…", "—"]
)
def test_punctuation_only_label_has_no_category(phantom):
    assert _clean_label(phantom) == ""
    assert _sanitize_name(phantom) == "background-task"


@pytest.mark.parametrize(
    "virama",
    ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
     "\U0001134d", "\U000116b6", "\U0001193d"],
)
def test_mc_virama_is_not_a_twin(virama):
    assert _clean_label("verify" + virama) == "verify_"
    assert _clean_label(virama) == ""


def test_visible_base_beyond_cap_does_not_attest():
    # The rendered (capped) label is punctuation-only even though a
    # visible base exists past the 160-char cap.
    assert _clean_label("." * 200 + "verify") == ""


def test_honest_labels_survive():
    assert _clean_label("answer-verify") == "answer-verify"
    assert _clean_label("проверка") == "проверка"
    assert _clean_label("café") == "café"
    assert _clean_label("task-2") == "task-2"
    assert _clean_label("\U0001f600") == "\U0001f600"  # emoji: So base


@pytest.mark.asyncio
async def test_punctuation_head_category_falls_back(caplog):
    async def boom():
        raise RuntimeError("secret")

    with caplog.at_level(logging.ERROR, logger="core.task_registry"):
        task = spawn(boom(), name="...:user-1")
        await asyncio.sleep(0.02)
    assert _category(task) == "background-task"
    assert "category=background-task" in caplog.text
    assert "category=..." not in caplog.text
    with pytest.raises(RuntimeError):
        await task
