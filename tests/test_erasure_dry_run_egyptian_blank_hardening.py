"""Erasure dry run must refuse Egyptian-blank / format-Mn twins.

Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
notehead (U+1D159, So) render as nothing, but erasure_dry_run.py's
local blank-glyph set lacked them (centre core.text_utils and the
cue/identity/instance/model_policy/migrations/dedupe/memory_import
modules were fixed earlier): "personal<blank>" attested as a parallel
partition beside the real group, so the report could call the real
group untouched while its flagged episode hid under the twin; a
blank-only uuid/group attested an object nobody can name (Lo/So pass
the visible-base check); and report labels kept the blanks, minting
twin kind/state rows. The invisible Mn modifiers (Mongolian FVS,
Egyptian mirror/damaged, Khitan filler) likewise survived inside
labels as twin spellings. Egyptian lost sign U+13443 and the real
notehead U+1D158 are visible and stay legal.
"""
import pytest

from core.erasure_dry_run import _groups, _inert_id, _inert_text
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
_FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_id_invisible_twin_refused(glyph):
    assert _inert_id("personal" + glyph) is None
    assert _inert_id("ep-1" + glyph) is None
    assert _inert_id(glyph + "personal") is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_blank_only_id_refused(glyph):
    assert _inert_id(glyph) is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_blank_group_not_a_parallel_partition(glyph):
    assert _groups(["personal", "personal" + glyph]) == ["personal"]


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_label_twin_folds_to_honest_label(glyph):
    assert _inert_text("chat" + glyph + "summary") == "chatsummary"
    assert _inert_text("PENDING" + glyph) == "PENDING"


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_invisible_only_label_is_unreadable(glyph):
    assert _inert_text(glyph) == ""


def test_honest_ids_and_labels_stay_legal():
    assert _inert_id("personal") == "personal"
    assert _inert_id("Велан") == "Велан"
    # Visible neighbours: Egyptian lost sign, real notehead.
    assert _inert_id(f"ep-{LOST_SIGN}") == f"ep-{LOST_SIGN}"
    assert _inert_id("ep-\U0001d158") == "ep-\U0001d158"
    assert _inert_text("café") == "café"
    assert _inert_text("chat_summary") == "chat_summary"
