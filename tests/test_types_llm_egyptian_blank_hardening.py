"""Egyptian-blank / null-notehead / format-Mn twins in types and llm.

Centre text_utils and sibling modules already refuse Egyptian full/half
blank (U+13441/U+13442, Lo) and the musical null notehead (U+1D159, So),
which render as nothing, plus invisible format-Mn modifiers (Mongolian
FVS, Egyptian mirror/damaged, Khitan filler).  Probed 2026-12-16:
core.types still attested "personal"+blank as a parallel scope/source
label, a blank alone as a label, "episodes"+blank/format-Mn as a counts
partition and kept the glyphs in a receipt reason; core.llm counted a
blank alone as visible provider content / message content and accepted
"chat"+Egyptian-blank as a workload context naming a parallel env
override.  Visible Egyptian lost sign U+13443 and the real notehead
U+1D158 stay legitimate.
"""
import pytest

from core.llm import (
    _clean_context,
    _clean_model_name,
    _first_choice_text,
    _has_visible,
    _has_visible_base,
    _validate_messages,
)
from core.types import (
    ContextReceipt,
    ContextResult,
    SearchResult,
    _clean_counts,
    _clean_labels,
)
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
_FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_types_label_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_labels(["personal" + glyph], name="failed_scopes")
    with pytest.raises(ValueError):
        _clean_labels(["pe" + glyph + "rsonal"], name="source_ids")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_types_blank_only_label_refused(glyph):
    with pytest.raises(ValueError):
        _clean_labels([glyph], name="source_ids")


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_types_counts_key_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_counts({"episodes" + glyph: 1}, name="source_counts")


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_types_receipt_status_and_scopes_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        ContextReceipt(status="OK" + glyph)
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=["personal" + glyph])
    with pytest.raises(ValueError):
        ContextResult(text="x", token_estimate=1,
                      failed_scopes=["personal" + glyph])
    with pytest.raises(ValueError):
        SearchResult(failed_scopes=["personal" + glyph])


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_types_receipt_reason_drops_blank(glyph):
    receipt = ContextReceipt(reason="ok" + glyph + "fine")
    assert receipt.reason == "okfine"
    assert ContextReceipt(reason=glyph).reason == ""


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_llm_blank_is_not_visible_content(glyph):
    assert _has_visible(glyph) is False
    assert _has_visible_base(glyph) is False
    with pytest.raises(TypeError):
        _validate_messages([{"role": "user", "content": glyph}])


@pytest.mark.parametrize("glyph", _BLANKS)
def test_llm_blank_only_provider_reply_refused(glyph):
    class _Msg:
        content = glyph

    class _Choice:
        finish_reason = "stop"
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    with pytest.raises(RuntimeError):
        _first_choice_text(_Resp(), what="chat")


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_llm_context_and_model_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_context("chat" + glyph)
    assert _clean_model_name("gpt-5" + glyph) == ""


def test_visible_egyptian_and_notehead_stay_legal():
    assert _clean_labels([f"x{LOST_SIGN}", "x\U0001d158"], name="source_ids")
    assert _has_visible(LOST_SIGN) is True
    assert _has_visible("\U0001d158") is True
    assert _clean_context("chat") == "chat"
    assert _clean_model_name("gpt-5") == "gpt-5"
    # Ordinary accented label stays legal.
    assert _clean_labels(["caf\u00e9"], name="source_ids") == ["caf\u00e9"]
