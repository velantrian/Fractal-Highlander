"""Canonical sign twins (Kelvin/Angstrom) must not mint parallel ids.

U+212A KELVIN SIGN and U+212B ANGSTROM SIGN are canonically equivalent
to K / A-with-ring and render identically, but their decomposition is
canonical, not compatibility, so is_mixed_script_identifier waved them
through: llm context "Kelvin" attested clean, its upper() kept K so
the KELVIN_OPENAI_MODEL env override was silently missed while lower()
folded to plain "kelvin" for model policy — a parallel workload
rendering as the real one. An exhaustive scan (2026-12-16) showed
these are the only two single-codepoint canonical decompositions into
a confusable-script letter that passed; CJK compatibility ideographs
and honest composed letters (é) stay legal.
"""
import pytest

from core import llm
from core.text_utils import is_mixed_script_identifier

TWINS = [
    "\u212aelvin",   # Kelvin sign rendering as K
    "vel\u212an",
    "\u212a",        # bare Kelvin sign
    "\u212bng",      # Angstrom sign rendering as Å
    "vel\u212bn",
    "chat_\u212aelvin",  # twin token after separator
]


@pytest.mark.parametrize("value", TWINS)
def test_canonical_sign_twin_identifier_refused(value):
    assert is_mixed_script_identifier(value) is True


@pytest.mark.parametrize("ctx", ["\u212aelvin", "\u212bng", "\u212a"])
def test_canonical_sign_context_refused(ctx):
    with pytest.raises(ValueError):
        llm._clean_context(ctx)


def test_kelvin_context_cannot_bypass_env_override(monkeypatch):
    monkeypatch.setenv("KELVIN_OPENAI_MODEL", "gpt-5.6-terra")
    assert llm._select_model_for_context("kelvin") == "gpt-5.6-terra"
    with pytest.raises(ValueError):
        llm._select_model_for_context("\u212aelvin")


@pytest.mark.parametrize("value", [
    "Kelvin", "velan", "v\u00e9lan", "\u00c5ng",
    "\u03c9\u03bc\u03ad\u03b3\u03b1",  # pure Greek token
    "\u8c48\u66f4",  # pure CJK token
])
def test_honest_identifiers_stay_legal(value):
    assert is_mixed_script_identifier(value) is False
