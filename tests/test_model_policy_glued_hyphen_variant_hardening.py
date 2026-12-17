"""Glued variant after hyphenated reasoning family (probed 2026-12-17).

"gpt-5mini"/"gpt-5terra" silently lost reasoning handling while the
glued "gpt5mini"/"o3mini" spellings kept it. A letter suffix after the
family is the same family; a digit ("gpt-55") stays a different one.
NFKC-stable o-twins ø/œ ("ø3") likewise refuse loudly like other
o-family twins; honest foreign names stay legal.
"""
import pytest

from core.model_policy import is_reasoning_model


@pytest.mark.parametrize("name", [
    "gpt-5mini", "gpt-5terra", "gpt-5x", "openai/gpt-5mini",
    "gpt-5", "gpt-5.6-terra", "o3mini",
])
def test_glued_hyphen_variant_recognised(name):
    assert is_reasoning_model(name) is True


@pytest.mark.parametrize("name", ["\u00f83", "\u00d83-mini", "\u01533", "\u01523-mini"])
def test_o_twin_refused(name):
    with pytest.raises(ValueError):
        is_reasoning_model(name)


@pytest.mark.parametrize("name", [
    "gpt-55", "gpt-50", "o34", "gpt-4o", "my-gpt-5",
    "\u043c\u043e\u0434\u0435\u043b\u044c-1", "\u03b13", "command-r+",
])
def test_honest_names_unchanged(name):
    assert is_reasoning_model(name) is False
