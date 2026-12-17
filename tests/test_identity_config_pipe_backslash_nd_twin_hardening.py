"""Identity/config pipe-backslash and Nd-digit twins.

Probed 2026-12-16: the central IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
registry (13 glyphs) and has_non_ascii_decimal_digit were wired into
authorship/memory_doctor but not into identity/config.
_clean_label('velan\\u00a6x', 'user_id') was accepted verbatim while
the honest 'velan|x' is legal and an honest backslash is refused, yet
U+2216 passed; all 13 glyphs were accepted in user_id/group_id/
person_name, cross-field and _identity_key never saw the twin, and
_validated_link_facts attested a driver uuid carrying a twin or an
Nd digit (U+0661). Config likewise let
MemorySettings(personal_group_id='a|x', project_group_id='a\\u00a6x')
through -- the scope collision was invisible -- and the Nd collision
'a1' vs 'a\\u0661' too.

Fix is refusal at the entrance, never canonicalisation onto the
honest spelling; the skeleton keys additionally fold the twins so a
legacy stored twin blocks the honest link/scope instead of sitting
beside it. Honest 'velan|x', 'personal|x', 'personal-1', 'Велан',
'café', 'Anne-Marie', "O'Neil", 'l·l' and identity 'Hawaiʻi' stay
legal.
"""
import re
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from core import identity
from core.config import MemorySettings, _group_identity_key
from core.identity import (
    _check_cross_field,
    _clean_label,
    _identity_key,
    _validated_link_facts,
)
from core.text_utils import IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES

GLYPHS = sorted(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES)
assert len(GLYPHS) == 13

# NFKC-stable non-ASCII decimal digits across scripts (Arabic-Indic,
# Extended Arabic-Indic, Devanagari, Bengali, Gurmukhi, Thai, Myanmar,
# Khmer, Mongolian, New Tai Lue, Ol Chiki). Each parses as ASCII "1".
ND_ONES = ["\u0661", "\u06f1", "\u0967", "\u09e7", "\u0a67", "\u0e51",
           "\u1041", "\u17e1", "\u1811", "\u19d1", "\u1c51"]


@pytest.mark.parametrize("glyph", GLYPHS)
@pytest.mark.parametrize("field", ["user_id", "group_id", "person_name"])
def test_identity_pipe_backslash_twin_refused(glyph, field):
    with pytest.raises(ValueError):
        _clean_label(f"velan{glyph}x", field)


@pytest.mark.parametrize("digit", ND_ONES)
@pytest.mark.parametrize("field", ["user_id", "group_id", "person_name"])
def test_identity_nd_digit_refused(digit, field):
    with pytest.raises(ValueError):
        _clean_label(f"velan{digit}", field)


def _link(uuid):
    return _validated_link_facts(SimpleNamespace(records=[
        {"other_users": 0, "other_persons": 0, "uuid": uuid}]))


@pytest.mark.parametrize("glyph", GLYPHS)
def test_driver_uuid_pipe_backslash_twin_not_attested(glyph):
    with pytest.raises(LookupError):
        _link(f"abc{glyph}def")


@pytest.mark.parametrize("digit", ND_ONES)
def test_driver_uuid_nd_digit_not_attested(digit):
    with pytest.raises(LookupError):
        _link(f"abc{digit}")


@pytest.mark.parametrize("glyph", GLYPHS)
def test_identity_key_folds_stored_twin_onto_honest_pipe(glyph):
    # Legacy stored twin must collide with the honest spelling in the
    # skeleton, so it blocks the honest link instead of paralleling it.
    assert _identity_key(f"velan{glyph}x") == _identity_key("velan|x")


@pytest.mark.parametrize("digit", ND_ONES)
def test_identity_key_folds_nd_digit_onto_ascii(digit):
    assert _identity_key(f"velan{digit}") == _identity_key("velan1")


@pytest.mark.parametrize("glyph", GLYPHS)
def test_cross_field_twin_caught(glyph):
    with pytest.raises(ValueError):
        _check_cross_field("velan|x", "Велан", f"velan{glyph}x")
    with pytest.raises(ValueError):
        _check_cross_field(f"velan{glyph}x", "Велан", "velan|x")
    with pytest.raises(ValueError):
        _check_cross_field("velan|x", f"velan{glyph}x", "personal")


@pytest.mark.parametrize("digit", ND_ONES)
def test_cross_field_nd_twin_caught(digit):
    with pytest.raises(ValueError):
        _check_cross_field("velan1", "Велан", f"velan{digit}")
    with pytest.raises(ValueError):
        _check_cross_field(f"velan{digit}", "Велан", "velan1")


def _simulate_cypher_skeleton(expr: str, value: str) -> str:
    """Apply the generated replace/toLower chain as Neo4j would."""
    pairs = re.findall(r",\s*'(.)',\s*'(.+?)'\)", expr)
    wrapping = expr[:expr.index("toLower(")].count("replace(")
    out = value
    for src, dst in pairs[:len(pairs) - wrapping]:
        out = out.replace(src, dst)
    out = out.lower()
    for src, dst in pairs[len(pairs) - wrapping:]:
        out = out.replace(src, dst)
    return out


@pytest.mark.parametrize("value",
                         [f"velan{g}x" for g in GLYPHS]
                         + [f"velan{d}" for d in ND_ONES]
                         + ["velan|x", "velan1", "Велан"])
def test_cypher_skeleton_matches_python_key(value):
    expr = identity._cypher_skeleton_expr("x")
    assert _simulate_cypher_skeleton(expr, value) == _identity_key(value)


@pytest.mark.parametrize("glyph", GLYPHS)
def test_config_group_pipe_backslash_twin_refused(glyph):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=f"personal{glyph}x")


@pytest.mark.parametrize("digit", ND_ONES)
def test_config_group_nd_digit_refused(digit):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=f"personal{digit}")


@pytest.mark.parametrize("glyph", GLYPHS)
def test_config_scope_collision_both_directions(glyph):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id="a|x",
                       project_group_id=f"a{glyph}x")
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=f"a{glyph}x",
                       project_group_id="a|x")


@pytest.mark.parametrize("digit", ND_ONES)
def test_config_nd_scope_collision_both_directions(digit):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id="a1",
                       project_group_id=f"a{digit}")
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=f"a{digit}",
                       project_group_id="a1")


@pytest.mark.parametrize("glyph", GLYPHS)
def test_config_group_key_folds_legacy_twin(glyph):
    assert _group_identity_key(f"a{glyph}x") == _group_identity_key("a|x")


@pytest.mark.parametrize("digit", ND_ONES)
def test_config_group_key_folds_nd_digit(digit):
    assert _group_identity_key(f"a{digit}") == _group_identity_key("a1")


@pytest.mark.parametrize("value,field", [
    ("velan|x", "user_id"),
    ("personal|x", "group_id"),
    ("personal-1", "group_id"),
    ("velan1", "user_id"),
    ("Велан", "person_name"),
    ("café", "person_name"),
    ("Anne-Marie", "person_name"),
    ("O'Neil", "person_name"),
    ("l·l", "person_name"),
    ("Hawaiʻi", "person_name"),
])
def test_identity_honest_spellings_stay_legal(value, field):
    assert _clean_label(value, field) == value


def test_config_honest_spellings_stay_legal():
    settings = MemorySettings(personal_group_id="personal|x",
                              project_group_id="personal-1")
    assert settings.personal_group_id == "personal|x"
    assert settings.project_group_id == "personal-1"


def test_config_hawaii_behaviour_unchanged():
    # Separate decision, not this fix: config refused Hawaiʻi before
    # and must keep refusing it (identity accepts it, see above).
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id="Hawaiʻi")


def test_honest_uuid_still_attested():
    assert _link("abc-123") == (0, 0, "abc-123")
