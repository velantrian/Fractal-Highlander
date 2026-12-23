"""Migrations must refuse Egyptian-blank / null-notehead twins.

Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
notehead (U+1D159, So) render as nothing, but migrations.py's local
blank-glyph set lacked them (centre core.text_utils, identity,
instance and model_policy were fixed earlier): "001<blank>.cypher"
ledger-matched as a different migration from "001.cypher" so its
statements would re-run, a blank-only id/checksum attested as a real
one, and a blank-only statement passed validation and took the
'applying' claim. The invisible Mn modifiers (Mongolian FVS,
Egyptian mirror/damaged, Khitan filler) likewise twinned checksum
and ledger status via _plain_or_none. Egyptian lost sign U+13443
and the real notehead U+1D158 are visible and stay legal.
"""
import pytest

from core.migrations import Migration, _is_canonical_migration_id, _plain_or_none
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
_FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_migration_id_invisible_twin_refused(glyph):
    assert not _is_canonical_migration_id("001" + glyph + ".cypher")
    with pytest.raises(ValueError):
        Migration(migration_id="001" + glyph + ".cypher",
                  checksum="abc123", statements=("RETURN 1",))


@pytest.mark.parametrize("glyph", _BLANKS)
def test_migration_blank_only_id_refused(glyph):
    assert not _is_canonical_migration_id(glyph)


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_migration_checksum_invisible_twin_refused(glyph):
    with pytest.raises(ValueError):
        Migration(migration_id="001.cypher", checksum="abc" + glyph,
                  statements=("RETURN 1",))


@pytest.mark.parametrize("glyph", _BLANKS)
def test_migration_blank_only_statement_refused(glyph):
    with pytest.raises(ValueError):
        Migration(migration_id="001.cypher", checksum="abc123",
                  statements=(glyph,))


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_ledger_plain_value_invisible_twin_refused(glyph):
    assert not _plain_or_none("applied" + glyph, max_len=64)
    assert not _plain_or_none("abc123" + glyph, max_len=128)


def test_honest_migration_still_works():
    mig = Migration(migration_id="001_init.cypher", checksum="abc123",
                    statements=("RETURN 1",))
    assert mig.migration_id == "001_init.cypher"
    assert _plain_or_none("applied", max_len=64)
    assert _plain_or_none(None, max_len=64)
    assert _plain_or_none("", max_len=64)


def test_visible_egyptian_lost_sign_and_notehead_stay_legitimate():
    # U+13443 lost sign and U+1D158 real notehead are visible.
    assert _is_canonical_migration_id(f"001{LOST_SIGN}.cypher")
    assert _plain_or_none("applied\U0001d158", max_len=64)
