"""Egyptian-blank / null-notehead / format-Mn twins in four core modules.

Centre text_utils and sibling modules already refuse Egyptian full/half
blank (U+13441/U+13442, Lo) and the musical null notehead (U+1D159, So),
which render as nothing, plus invisible format-Mn modifiers (Mongolian
FVS, Egyptian mirror/damaged, Khitan filler).  Probed 2026-12-16:
core.chat_persistence attested "owner"+blank and a blank alone as a
user/conversation id; core.ingest_atomicity attested "personal"+blank
as a claim namespace, a blank alone as a group/fingerprint/user id and
kept blanks/format-Mn in the inert error type; core.memory_doctor
attested "gpt-5"+blank as a clean model name and a blank alone as a
visible identity; core.memory_ops attested "owner"+blank / blank alone
as an id, "chat"+blank/format-Mn as a source label and a blank alone as
visible content.  Visible Egyptian lost sign U+13443 and the real
notehead U+1D158 stay legitimate.
"""
import pytest

from core.chat_persistence import _require_id
from core.ingest_atomicity import (
    _clean_id as ingest_clean_id,
    _clean_part,
    _has_visible_base,
    _inert_error_type,
)
from core.memory_doctor import _has_visible_identity, _is_clean_model_name, _safe_text
from core.memory_ops import _canon_marker, _clean_id, _clean_label, _has_visible, _stored_id
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
_FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]
_ALL = _BLANKS + _FORMAT_MN


@pytest.mark.parametrize("glyph", _ALL)
def test_chat_persistence_blank_twin_and_blank_only_refused(glyph):
    with pytest.raises(ValueError):
        _require_id("owner" + glyph, "user_id")
    with pytest.raises(ValueError):
        _require_id(glyph, "conversation_id")


@pytest.mark.parametrize("glyph", _ALL)
def test_ingest_claim_and_id_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_part("personal" + glyph, "group_id")
    with pytest.raises(ValueError):
        _clean_part(glyph, "fingerprint")
    with pytest.raises(ValueError):
        ingest_clean_id("owner" + glyph, "user_id")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_ingest_blank_is_not_visible_base(glyph):
    assert _has_visible_base(glyph) is False


@pytest.mark.parametrize("glyph", _ALL)
def test_ingest_inert_error_type_drops_blank(glyph):
    assert glyph not in _inert_error_type("err" + glyph)


@pytest.mark.parametrize("glyph", _ALL)
def test_memory_doctor_model_blank_twin_refused(glyph):
    assert _is_clean_model_name("gpt-5" + glyph) is False
    assert glyph not in _safe_text("gpt-5" + glyph)


@pytest.mark.parametrize("glyph", _BLANKS)
def test_memory_doctor_blank_is_not_visible_identity(glyph):
    assert _has_visible_identity(glyph) is False


@pytest.mark.parametrize("glyph", _ALL)
def test_memory_ops_id_and_label_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_id("owner" + glyph, "user_id")
    with pytest.raises(ValueError):
        _clean_id(glyph, "user_id")
    with pytest.raises(ValueError):
        _clean_label("chat" + glyph, "source_description")
    assert _stored_id("owner" + glyph) is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_memory_ops_blank_is_not_visible(glyph):
    assert _has_visible(glyph) is False
    with pytest.raises(ValueError):
        _clean_label(glyph, "source_description")


@pytest.mark.parametrize("glyph", _ALL)
def test_memory_ops_canon_marker_blank_does_not_evade(glyph):
    assert _canon_marker("chat" + glyph + "_turn") == "chat_turn"


def test_visible_egyptian_and_notehead_stay_legitimate():
    lost, notehead = LOST_SIGN, "\U0001d158"
    assert _require_id("owner", "user_id") == "owner"
    assert _clean_part("personal", "group_id") == "personal"
    assert _is_clean_model_name("gpt-5") is True
    assert _clean_id("owner", "user_id") == "owner"
    assert _clean_label("chat", "source_description") == "chat"
    # Visible glyphs are not blanks: they carry visible content.
    assert _has_visible_base(lost) is True
    assert _has_visible_identity(notehead) is True
    assert _has_visible(lost) is True
    assert _clean_label("sign " + lost, "source_description") == "sign " + lost
