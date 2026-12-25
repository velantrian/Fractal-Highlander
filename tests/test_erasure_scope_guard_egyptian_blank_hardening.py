"""Egyptian blanks / null notehead / invisible Mn must not twin an erasure id.

Probe before the fix: erasure_scope._inert_id accepted "personal" +
U+13441/U+13442 (Lo) and U+1D159 (So), and each blank alone as an id;
erasure_guard._clean_id accepted the U+1D159 twin, a Cyrillic twin with
U+13441, and each blank alone. An erasure scoped to the twin would
publish the real group/object as untouched. Invisible Mn (Mongolian
FVS, Egyptian mirror/damaged, Khitan filler) was refused only
incidentally via mixed-script detection; it is now refused explicitly,
same policy as erasure_dry_run. Visible lost sign U+13443 and real
notehead U+1D158 stay legal.
"""
import pytest

from core.erasure_guard import _clean_id
from core.erasure_scope import _inert_id, _require_id
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f", "\U00013440",
             "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_scope_refuses_twin_and_blank_only(glyph):
    assert _inert_id("personal" + glyph) is None
    assert _inert_id("привет" + glyph) is None
    assert _inert_id(glyph) is None
    with pytest.raises(ValueError):
        _require_id("personal" + glyph, "group_id")


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_guard_refuses_twin_and_blank_only(glyph):
    with pytest.raises(ValueError):
        _clean_id("personal" + glyph, "group_id")
    with pytest.raises(ValueError):
        _clean_id("привет" + glyph, "group_id")
    with pytest.raises(ValueError):
        _clean_id(glyph, "uuid")


@pytest.mark.parametrize("good", ["personal", "привет", "u1", "☀",
                                  LOST_SIGN, "\U0001d158"])
def test_honest_ids_still_pass(good):
    assert _inert_id(good) == good
    assert _clean_id(good, "group_id") == good


def test_scope_keeps_cafe_and_guard_keeps_internal_space():
    assert _inert_id("café") == "café"
    assert _clean_id("my group", "group_id") == "my group"
