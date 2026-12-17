"""Memory doctor invisible model names must not attest health (2026-12-15).

Probed defects: a model name made only of blank glyphs / private-use /
noncharacters passed strip() and attested model_policy "ok" with no
visible model at all, and _safe_text passed Co/Cn/blank glyphs through,
so "gpt" + U+E000 forged a visually identical twin in the report.
"""
import asyncio

import pytest

from core import memory_doctor
from core.memory_doctor import _has_visible_identity, _safe_text

INVISIBLE = ["\ue000", "\ufffe", "\u2800", "\u3164", "\ufffc",
             "\u034f", "\u17b4", "\u115f", "\uffa0"]


@pytest.mark.parametrize("ch", INVISIBLE)
def test_safe_text_neutralises_invisible_glyphs(ch):
    assert _safe_text("gpt" + ch) == "gpt?"


@pytest.mark.parametrize("ch", INVISIBLE + ["\u0301", " ", "\u00a0"])
def test_invisible_only_name_has_no_identity(ch):
    assert not _has_visible_identity(ch * 3)


def test_visible_names_keep_identity():
    assert _has_visible_identity("gpt-5")
    assert _has_visible_identity("модель")
    assert _has_visible_identity("\U0001f600")  # emoji name stays legal


class _LLM:
    openai_model = "\u2800\ue000"  # invisible-only
    graphiti_openai_model = "g"
    graphiti_openai_small_model = "s"
    embedding_model = "e"


class _Mem:
    recall_mode = "auto"


class _Cfg:
    llm = _LLM()
    memory = _Mem()

    def validate(self):
        return []


class _Driver:
    async def execute_query(self, q):
        class _R:
            records = [{"ok": 1}]

        return _R()


class _Graphiti:
    driver = _Driver()


def test_invisible_model_does_not_attest_ok(monkeypatch):
    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Cfg())
    report = asyncio.run(memory_doctor.collect_memory_status(_Graphiti()))
    policy = next(c for c in report["checks"] if c["name"] == "model_policy")
    assert policy["status"] == "error"
    assert report["status"] == "error"
    # The report itself carries no invisible twin glyphs.
    assert "\ue000" not in policy["details"]["chat_model"]
    assert "\u2800" not in policy["details"]["chat_model"]
