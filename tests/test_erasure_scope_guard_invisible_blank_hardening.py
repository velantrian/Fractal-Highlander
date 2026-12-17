"""Invisible/blank twins must not mint a parallel erasure partition.

Probe before the fix: erasure_scope._inert_id and erasure_guard._clean_id
accepted "personal"+U+2800 / private-use Co / noncharacter Cn /
object-replacement U+FFFC, and invisible-only / punctuation-only ids,
while erasure_dry_run already refused them. An erasure scoped to the twin
would publish the real group/object as untouched.
"""
import pytest

from core.erasure_guard import _clean_id
from core.erasure_scope import _inert_id, _require_id

BLANK_SUFFIXES = ["\u2800", "\ue000", "\ufffe", "\ufffc", "\u115f", "\u1160",
                  "\u034f", "\u17b4", "\u17b5", "\uffa0", "\U000f0000"]


@pytest.mark.parametrize("suffix", BLANK_SUFFIXES)
def test_scope_refuses_blank_twin(suffix):
    assert _inert_id("personal" + suffix) is None
    assert _inert_id("u1" + suffix) is None


@pytest.mark.parametrize("suffix", BLANK_SUFFIXES)
def test_guard_refuses_blank_twin(suffix):
    with pytest.raises(ValueError):
        _clean_id("personal" + suffix, "group_id")


@pytest.mark.parametrize("bad", ["\u2800", "\ue000", "\ufffe", "\u0301", "...", "---", "___"])
def test_invisible_or_punctuation_only_id_refused(bad):
    assert _inert_id(bad) is None
    with pytest.raises(ValueError):
        _clean_id(bad, "uuid")
    with pytest.raises(ValueError):
        _require_id(bad, "uuid")


@pytest.mark.parametrize("good", ["personal", "u1", "привет", "🧠", "a-b_c:1"])
def test_honest_ids_still_pass(good):
    assert _inert_id(good) == good
    assert _clean_id(good, "group_id") == good


def test_guard_keeps_internal_space_and_scope_keeps_cafe():
    assert _clean_id("my group", "group_id") == "my group"
    assert _inert_id("café") == "café"
