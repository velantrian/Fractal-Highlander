"""Invisible glyphs must not mint fingerprint/entity twins (2026-12-15).

Probed before the fix: private-use Co, noncharacters, braille blank,
object replacement, CGJ, Hangul fillers and variation selectors made
"velan memory" fingerprint as a different episode; Hangul fillers
survived normalize_fact/query/entity and bypassed the entity stop
list; "это <Co>ошибка" evaded correction detection; str/int subclass
__eq__/__len__/__lt__ lies attested hash-like, oversize entities and
negative truncation caps.
"""
import pytest

from core.text_utils import (
    fingerprint,
    is_correction_text,
    is_hash_like,
    legacy_fingerprint,
    normalize_entity_name,
    normalize_fact,
    normalize_query,
    normalize_text,
    truncate_text,
)

ZERO_WIDTH = [
    "\ue000", "\uf8ff", "\U000f0000", "\U0010fffd",  # private-use Co
    "\ufdd0", "\ufdef", "\ufffe", "\U0001fffe", "\U0010ffff",  # noncharacters
    "\u034f", "\u17b4", "\u17b5",  # CGJ, Khmer inherent
    "\ufe0f", "\U000e0100",  # variation selectors
]
BLANK_WIDTH = ["\u115f", "\u1160", "\u2800", "\ufffc"]


@pytest.mark.parametrize("glyph", ZERO_WIDTH)
def test_zero_width_glyph_does_not_split_fingerprint(glyph):
    assert fingerprint("velan memory") == fingerprint("velan" + glyph + " memory")
    assert normalize_text("velan" + glyph + "memory") == "velanmemory"
    assert normalize_fact("velan" + glyph + "memory") == "velanmemory"
    assert normalize_query("velan" + glyph + "memory") == "velanmemory"


@pytest.mark.parametrize("glyph", BLANK_WIDTH)
def test_blank_width_glyph_separates_words(glyph):
    assert fingerprint("velan memory") == fingerprint("velan" + glyph + "memory")
    assert normalize_text("velan" + glyph + "memory") == "velan memory"
    assert normalize_fact("velan" + glyph + "memory") == "velan memory"
    assert normalize_query("velan" + glyph + "memory") == "velan memory"
    assert normalize_entity_name("velan" + glyph + "memory") == "velan memory"


@pytest.mark.parametrize("glyph", ZERO_WIDTH + BLANK_WIDTH)
def test_invisible_glyph_does_not_bypass_entity_stop_words(glyph):
    assert normalize_entity_name("project" + glyph) is None


def test_visible_text_unchanged():
    assert normalize_text("Велан память ё") == "велан память е"
    assert normalize_entity_name("Велантрийцы") == "велантрийцы"
    assert fingerprint("velan memory") != fingerprint("velan memories")


def test_legacy_fingerprint_untouched_for_stored_proof_keys():
    # Settlement accepts {fingerprint, legacy_fingerprint}; the legacy
    # scheme must keep resolving digests stored before this hardening.
    assert legacy_fingerprint("velan\ue000 memory") != fingerprint("velan memory")


def test_correction_detection_not_evaded_by_invisible_glyph():
    assert is_correction_text("это \ue000ошибка")
    assert is_correction_text("это\u2800ошибка")
    assert not is_correction_text("это не ошибка")


class _EvilStr(str):
    def __eq__(self, other):
        return True

    def __len__(self):
        return 3

    def __hash__(self):
        return 1


def test_is_hash_like_reads_stored_characters():
    assert is_hash_like(_EvilStr("zzz")) is False
    assert is_hash_like(_EvilStr("a" * 300)) is False
    assert is_hash_like("a" * 64) is True
    assert is_hash_like("") is True
    assert is_hash_like(None) is True
    assert is_hash_like(0) is False


def test_entity_name_cap_reads_stored_characters():
    assert normalize_entity_name(_EvilStr("velan " * 20000)) is None


class _EvilInt(int):
    def __lt__(self, other):
        return False


def test_truncate_cap_reads_stored_int():
    with pytest.raises(ValueError):
        truncate_text("hello world", _EvilInt(-5))
    assert truncate_text("hello world", _EvilInt(5)) == "hello..."
