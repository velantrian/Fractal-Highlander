"""Centre: exotic Latin look-alike blocks in mixed-script identifiers.

The latin bucket in _CONFUSABLE_SCRIPTS covered ASCII, Latin-1
Supplement/Extended-A/B (00C0-024F) and Latin Extended Additional
(1E00-1EFF), but five further blocks hold letters that render as
plain Latin twins and carry no compatibility decomposition, so the
NFKC-compat guard never saw them:

- IPA Extensions (0250-02AF): U+0251 LATIN SMALL LETTER ALPHA
  renders as "a", U+0261 script g as "g", U+025B open e as "e";
- Phonetic Extensions (1D00-1D7F): small capitals U+1D00/U+1D04/
  U+1D07 render as A/C/E at small size;
- Latin Extended-C (2C60-2C7F): U+2C6D capital alpha ~ A;
- Latin Extended-D (A720-A7FF): twins such as U+A7B5 small beta;
- Latin Extended-E (AB30-AB6F): U+AB53 small chi ~ x.

"vel" + U+0251 + "n" therefore passed as a clean identifier twin of
"velan", minting a parallel owner partition, and "summ" + U+0251 +
"ry" silently rerouted model policy -- the same silent-twin class
as Cyrillic/Coptic look-alikes. These blocks form their own bucket:
mixing them with plain Latin/Cyrillic/Greek is refused, while a
pure identifier written wholly in one such block stays valid, as
pure Coptic/Lisu/Osage ids do.
"""
import pytest

from core.instance import get_instance_user_id
from core.model_policy import default_model_for_context, is_reasoning_model
from core.text_utils import is_mixed_script_identifier

LOOKALIKES = [
    "ɑ",  # U+0251 LATIN SMALL LETTER ALPHA ~ a (IPA Extensions)
    "ɡ",  # U+0261 LATIN SMALL LETTER SCRIPT G ~ g
    "ɛ",  # U+025B LATIN SMALL LETTER OPEN E ~ e
    "ᴀ",  # U+1D00 LATIN LETTER SMALL CAPITAL A ~ A (Phonetic Ext.)
    "ᴄ",  # U+1D04 LATIN LETTER SMALL CAPITAL C ~ C
    "ᴇ",  # U+1D07 LATIN LETTER SMALL CAPITAL E ~ E
    "Ɑ",  # U+2C6D LATIN CAPITAL LETTER ALPHA ~ A (Extended-C)
    "\ua7b5",  # U+A7B5 LATIN SMALL LETTER BETA (Extended-D)
    "\uab53",  # U+AB53 LATIN SMALL LETTER CHI ~ x (Extended-E)
]


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_lookalike_mixed_with_latin_is_refused(glyph):
    assert is_mixed_script_identifier("vel" + glyph + "n") is True
    assert is_mixed_script_identifier(glyph + "velan") is True
    # Mixed with Cyrillic is the same twin class.
    assert is_mixed_script_identifier("вел" + glyph + "н") is True


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_lookalike_owner_id_is_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "vel" + glyph + "n")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_lookalike_model_routing_is_refused_loudly():
    with pytest.raises(ValueError):
        default_model_for_context("summɑry")
    with pytest.raises(ValueError):
        default_model_for_context("summᴀry")
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-ᴏ")


def test_pure_lookalike_block_ids_stay_valid(monkeypatch):
    for pure in ("ɑɡɛ", "ᴀᴄᴇ", "velan", "велан", "café"):
        assert is_mixed_script_identifier(pure) is False
    monkeypatch.setenv("FRACTAL_USER_ID", "ɑɡɛ")
    assert get_instance_user_id() == "ɑɡɛ"


def test_scripts_without_latin_lookalikes_stay_unrestricted():
    assert is_mixed_script_identifier("velan中") is False
    assert is_mixed_script_identifier("velअn") is False
    assert default_model_for_context("summary") == "gpt-5.6-luna"
    assert is_reasoning_model("gpt-5") is True
