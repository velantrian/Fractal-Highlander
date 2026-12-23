"""Identity link must refuse Egyptian-blank / null-notehead twins.

Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
notehead (U+1D159, So) render as nothing, but identity.py's local
blank-glyph set lacked them (centre core.text_utils, instance and
model_policy were fixed earlier): "Велан"+U+13441 minted a parallel
person, "personal"+U+13442 a parallel partition, a blank-only
U+13441 attested an unreadable person (Lo passes the visible-basis
check), and a driver uuid carrying one was attested as the link.
Egyptian lost sign U+13443 and the real notehead U+1D158 are visible
and stay legal.
"""
import pytest

from core.identity import _clean_label, _validated_link_facts
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]


@pytest.mark.parametrize("glyph", _BLANKS)
@pytest.mark.parametrize(
    "value,field",
    [
        ("velan", "user_id"),
        ("Велан", "person_name"),
        ("personal", "group_id"),
    ],
)
def test_identity_label_blank_twin_refused(glyph, value, field):
    with pytest.raises(ValueError):
        _clean_label(value + glyph, field)


@pytest.mark.parametrize("glyph", _BLANKS)
def test_identity_label_blank_inside_refused(glyph):
    with pytest.raises(ValueError):
        _clean_label("Ве" + glyph + "лан", "person_name")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_identity_blank_only_person_refused(glyph):
    with pytest.raises(ValueError):
        _clean_label(glyph, "person_name")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_identity_driver_uuid_blank_twin_not_attested(glyph):
    class _Result:
        records = [{"other_users": 0, "other_persons": 0,
                    "uuid": "u1" + glyph}]

    with pytest.raises(LookupError):
        _validated_link_facts(_Result())


def test_honest_identity_labels_still_work():
    assert _clean_label("velan", "user_id") == "velan"
    assert _clean_label("Велан Velan", "person_name") == "Велан Velan"
    assert _clean_label("personal", "group_id") == "personal"

    class _Result:
        records = [{"other_users": 0, "other_persons": 0, "uuid": "u1"}]

    assert _validated_link_facts(_Result()) == (0, 0, "u1")


def test_visible_egyptian_lost_sign_stays_legitimate():
    # U+13443 is a visible lost sign, not a blank twin.
    assert _clean_label(f"velan{LOST_SIGN}", "user_id") == f"velan{LOST_SIGN}"
