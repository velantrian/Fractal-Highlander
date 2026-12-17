"""Memory doctor combining/variation/virama twins must not attest ok.

Probed defects (2026-12-15): _is_invisible missed Mn/Me and Mc viramas,
so "gpt-4" + U+FE0F (variation selector), "gpt" + U+A9C0 (Mc virama),
NFD "cafe\\u0301", fullwidth "ｇｐｔ", a Cyrillic homoglyph inside "gpt"
and a space-padded name all attested model_policy "ok" and reached the
report as visually identical twins; "$" (Sc) attested a phantom model.
"""
import asyncio

import pytest

from core import memory_doctor
from core.memory_doctor import _is_clean_model_name, _safe_text

TWINS = [
    "gpt-4\ufe0f",        # variation selector (Mn)
    "gpt-4\U000e0100",    # variation selector supplement (Mn)
    "gpt-4\u0301",        # combining acute left after a digit (Mn)
    "cafe\u0301",         # NFD spelling of café
    "gpt\ua9c0",          # Mc virama
    "gpt\U000111c0",      # Mc virama, Sharada
    "gpt\u20e3",          # enclosing keycap (Me)
    "ｇｐｔ-４",          # fullwidth compatibility twin
    "gpt\u0430",          # Cyrillic а homoglyph
    " gpt-4",             # padded
    "gpt-4 ",             # padded
    "$",                  # currency-only phantom
    "x" * 5000,           # unbounded name
    "",
]


@pytest.mark.parametrize("name", TWINS)
def test_twin_model_names_refused(name):
    assert not _is_clean_model_name(name)


@pytest.mark.parametrize(
    "name", ["gpt-4o", "claude-sonnet-4", "модель", "auto", "gpt-ø",
             "किताब", "\U0001f600", "text-embedding-3-small"])
def test_honest_model_names_stay_legal(name):
    assert _is_clean_model_name(name)


def test_safe_text_neutralises_combining_twins():
    assert _safe_text("gpt-4\ufe0f") == "gpt-4?"
    assert _safe_text("gpt\ua9c0") == "gpt?"
    assert _safe_text("gpt\u20e3") == "gpt?"


def test_safe_text_folds_honest_nfd_and_fullwidth():
    assert _safe_text("cafe\u0301") == "café"
    assert _safe_text("ｇｐｔ-４") == "gpt-4"
    # Devanagari Mc vowel sign is visible and legitimate.
    assert _safe_text("किताब") == "किताब"


class _LLM:
    openai_model = "gpt-4\ufe0f"  # invisible twin of gpt-4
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


def test_twin_model_does_not_attest_ok(monkeypatch):
    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Cfg())
    report = asyncio.run(memory_doctor.collect_memory_status(_Graphiti()))
    policy = next(
        c for c in report["checks"] if c["name"] == "model_policy")
    assert policy["status"] == "error"
    assert report["status"] == "error"
    assert "\ufe0f" not in policy["details"]["chat_model"]
