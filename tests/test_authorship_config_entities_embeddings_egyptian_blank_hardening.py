"""Egyptian-blank / null-notehead / format-Mn twins in four core modules.

Centre text_utils and sibling modules already refuse Egyptian full/half
blank (U+13441/U+13442, Lo) and the musical null notehead (U+1D159, So),
which render as nothing, plus invisible format-Mn modifiers (Mongolian
FVS, Egyptian mirror/damaged, Khitan filler).  Probed 2026-12-16:
core.authorship attested "owner"+blank and a blank alone as an author
id; core.config accepted "gpt-5"+blank as a model, "personal"+null
notehead / format-Mn as a group identity and a blank alone as a present
secret; core.custom_entities accepted blank/format-Mn twins in identity
and prose fields and a blank alone as a visible name/description;
core.embeddings accepted "text-emb"+blank as an inert model name and a
blank alone as visible embedding text.  Visible Egyptian lost sign
U+13443 and the real notehead U+1D158 stay legitimate.
"""
import pytest

from core.authorship import _clean_id
from core.config import _clean_required, _clean_secret
from core.custom_entities import _identity, _prose
from core.embeddings import _normalise, _has_visible_base, _inert
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
_FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]
_ALL = _BLANKS + _FORMAT_MN


@pytest.mark.parametrize("glyph", _ALL)
def test_authorship_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_id("owner" + glyph, "user_id")
    with pytest.raises(ValueError):
        _clean_id("own" + glyph + "er", "episode_uuid")


@pytest.mark.parametrize("glyph", _ALL)
def test_authorship_blank_only_refused(glyph):
    with pytest.raises(ValueError):
        _clean_id(glyph, "user_id")


@pytest.mark.parametrize("glyph", _ALL)
def test_config_model_and_identity_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_required("gpt-5" + glyph, field="model")
    with pytest.raises(ValueError):
        _clean_required("personal" + glyph, field="group", identity=True)


@pytest.mark.parametrize("glyph", _ALL)
def test_config_secret_blank_twin_and_blank_only_refused(glyph):
    with pytest.raises(ValueError):
        _clean_secret("sk-abc" + glyph, field="key")
    with pytest.raises(ValueError):
        _clean_secret(glyph, field="key")


@pytest.mark.parametrize("glyph", _ALL)
def test_custom_entities_identity_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _identity("owner" + glyph)
    with pytest.raises(ValueError):
        _identity(glyph)


@pytest.mark.parametrize("glyph", _ALL)
def test_custom_entities_prose_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _prose("real text" + glyph)
    with pytest.raises(ValueError):
        _prose(glyph)


@pytest.mark.parametrize("glyph", _ALL)
def test_embeddings_model_blank_twin_not_inert(glyph):
    assert _inert("text-emb" + glyph) is False


@pytest.mark.parametrize("glyph", _BLANKS)
def test_embeddings_blank_is_not_visible_base_or_text(glyph):
    assert _has_visible_base(glyph) is False
    assert _normalise(glyph) == ""


def test_visible_egyptian_and_notehead_stay_legitimate():
    lost, notehead = LOST_SIGN, "\U0001d158"
    assert _clean_id("owner", "user_id") == "owner"
    assert _clean_required("gpt-5", field="model") == "gpt-5"
    assert _identity("Велан") == "Велан"
    assert _prose("real text") == "real text"
    assert _inert("text-emb") is True
    # Visible glyphs are not blanks: they carry visible content.
    assert _has_visible_base(lost) is True
    assert _normalise(notehead) == notehead
    assert _prose("sign " + lost) == "sign " + lost
