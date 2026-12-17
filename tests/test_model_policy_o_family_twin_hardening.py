"""O-family homoglyph twins with no Latin letter to trip mixed-script.

"o3" written with Greek omicron / Cyrillic o / Armenian o / Coptic o /
Cherokee / IPA / small-capital o contains no Latin letter, so
is_mixed_script_identifier stayed silent and reasoning handling was
lost quietly (probed 2026-12-17, twice identical). Refuse loudly like
the other twins; honest foreign names stay legal.
"""
import pytest

from core.model_policy import is_reasoning_model

O_TWINS = ["\u03bf", "\u039f", "\u043e", "\u041e", "\u0585", "\u0555",
           "\u2c9f", "\u2c9e", "\u13be", "\u1d0f", "\u0254", "\u0275"]


@pytest.mark.parametrize("twin", O_TWINS)
@pytest.mark.parametrize("digit", ["1", "3", "4"])
def test_o_family_twin_refused(twin, digit):
    with pytest.raises(ValueError):
        is_reasoning_model(f"{twin}{digit}")


@pytest.mark.parametrize("name", [
    "\u03bf3-\u03b1",          # suffix in same script, still a twin
    "\u03bf3\u03b1",           # glued non-ASCII suffix
    "\u043c\u043e\u0434\u0435\u043b\u044c_\u03bf3",  # underscore suffix
    "\u03bf3_\u03b1",
])
def test_o_family_twin_suffix_refused(name):
    with pytest.raises(ValueError):
        is_reasoning_model(name)


@pytest.mark.parametrize("name,expected", [
    ("o3", True),
    ("o3-mini", True),
    ("o1", True),
    ("gpt-5", True),
    ("\u043c\u043e\u0434\u0435\u043b\u044c-1", False),  # honest foreign
    ("\u03b13", False),        # Greek alpha + digit is not an o-twin
    ("\u03bf34", False),       # no family boundary, like gpt-50
    ("03", False),
    ("\u03bfmega-3", None),    # Latin letters present: mixed-script raises
])
def test_honest_names_unchanged(name, expected):
    if expected is None:
        with pytest.raises(ValueError):
            is_reasoning_model(name)
    else:
        assert is_reasoning_model(name) is expected
