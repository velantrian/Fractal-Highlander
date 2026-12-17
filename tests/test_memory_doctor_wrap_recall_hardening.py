"""Memory doctor must not attest wrap/space model spellings or bad recall.

Probed 2026-12-16: "[gpt-5]", "gpt 5", "gpt;rm" and a 300-char name all
attested model_policy "ok" although model_policy._reject_dirty refuses
wrap characters/interior space and caps models at 256 chars, and
recall_mode="banana"/"AUTO" attested ok although config only ever
stores the exact Literal off/auto/always (mutated config bypass).
"""
import asyncio

import pytest

from core import memory_doctor
from core.memory_doctor import _is_clean_model_name

WRAP = list("[](){}<>'\"`,;!?*#$%&^=")


@pytest.mark.parametrize("ch", WRAP)
def test_wrap_char_model_names_refused(ch):
    assert not _is_clean_model_name(f"gpt{ch}5")
    assert not _is_clean_model_name(f"{ch}gpt-5{ch}")


@pytest.mark.parametrize("name", ["gpt 5", "gpt-5 terra", "g" * 257])
def test_space_and_overlong_model_names_refused(name):
    assert not _is_clean_model_name(name)


@pytest.mark.parametrize(
    "name",
    ["gpt-5.6-terra", "openai/gpt-5", "command-r+", "~anthropic/claude",
     "gpt-ø", "модель", "g" * 256, "text-embedding-3-small"],
)
def test_honest_model_names_stay_legal(name):
    assert _is_clean_model_name(name)


class _LLM:
    openai_model = "gpt-5.6-terra"
    graphiti_openai_model = "g"
    graphiti_openai_small_model = "s"
    embedding_model = "e"


class _Driver:
    async def execute_query(self, q):
        class _R:
            records = [{"ok": 1}]

        return _R()


class _Graphiti:
    driver = _Driver()


def _status(monkeypatch, recall_mode):
    class _Mem:
        pass

    _Mem.recall_mode = recall_mode

    class _Cfg:
        llm = _LLM()
        memory = _Mem()

        def validate(self):
            return []

    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Cfg())
    out = asyncio.run(memory_doctor.collect_memory_status(_Graphiti()))
    return next(c for c in out["checks"] if c["name"] == "model_policy")


@pytest.mark.parametrize("mode", ["banana", "AUTO", " auto", "auto ", ""])
def test_noncanonical_recall_mode_not_ok(monkeypatch, mode):
    assert _status(monkeypatch, mode)["status"] == "error"


@pytest.mark.parametrize("mode", ["off", "auto", "always"])
def test_canonical_recall_mode_ok(monkeypatch, mode):
    assert _status(monkeypatch, mode)["status"] == "ok"
