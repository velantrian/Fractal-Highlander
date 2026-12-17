"""Small-capital twins and glued reasoning names in model_policy.

Small-capital/IPA glyphs render as the Latin name yet carry no Latin
letter, so the mixed-script check stayed silent: a small-caps
"gpt-5" silently lost reasoning handling and a small-caps
"summary"/"general" silently rerouted to the expensive chat model
(probed 2026-12-17, HOLES=11/26). Refuse loudly like the o-family
twins. Glued honest spellings ("gpt5", "o3mini") are recognised as
the reasoning family, like "gpt_5" before them; a digit right after
the family digit ("gpt50", "o34") stays a different family.
"""
import pytest

from core.model_policy import default_model_for_context, is_reasoning_model


@pytest.mark.parametrize("name", [
    "\u0262\u1d18\u1d1b-5",                 # small-caps gpt-5
    "\u0262\u1d18\u1d1b-5.6-terra",
    "openai/\u0262\u1d18\u1d1b-5",
    "\u1d0f3-mini",                          # small-caps o3-mini
    "gpt-5\u1d1b",                           # trailing small-caps twin
])
def test_smallcaps_model_twin_refused(name):
    with pytest.raises(ValueError):
        is_reasoning_model(name)


@pytest.mark.parametrize("context", [
    "\ua731\u1d1c\u1d0d\u1d0d\u1d00\u0280\u028f",   # small-caps summary
    "\u0262\u1d07\u0274\u1d07\u0280\u1d00\u029f",   # small-caps general
])
def test_smallcaps_context_twin_refused(context):
    with pytest.raises(ValueError):
        default_model_for_context(context)


@pytest.mark.parametrize("name", [
    "gpt5", "gpt5.6", "gpt5.6-terra", "gpt5-terra", "gpt5mini",
    "openai/gpt5", "openai_gpt5", "o3mini", "o1mini", "o4mini",
    "o3-mini", "gpt-5", "o3",
])
def test_glued_reasoning_name_recognised(name):
    assert is_reasoning_model(name) is True


@pytest.mark.parametrize("name,expected", [
    ("gpt-50", False),
    ("gpt50", False),
    ("o34", False),
    ("o10", False),
    ("gpt-4o", False),
    ("my-gpt-5", False),
    ("command-r+", False),
    ("\u043c\u043e\u0434\u0435\u043b\u044c-1", False),  # honest foreign
    ("\u03b13", False),
])
def test_honest_names_unchanged(name, expected):
    assert is_reasoning_model(name) is expected


@pytest.mark.parametrize("context,expected", [
    ("summary", "gpt-5.6-luna"),
    ("general", "gpt-5.6-luna"),
    ("chat", "gpt-5.6-terra"),
])
def test_honest_contexts_unchanged(context, expected):
    assert default_model_for_context(context) == expected
