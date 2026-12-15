import pytest

from core.text_utils import (
    fingerprint,
    is_correction_text,
    legacy_fingerprint,
    split_into_paragraphs,
    split_into_semantic_chunks,
    truncate_text,
)


def test_fingerprint_folds_yo_invisible_and_compatibility_forms():
    assert fingerprint("Ёлка") == fingerprint("елка")
    assert fingerprint("Велан\u200b") == fingerprint("Велан")
    assert fingerprint("\ufeffВелан") == fingerprint("Велан")
    assert fingerprint("Ｖelan") == fingerprint("Velan")
    assert fingerprint("  Hello   World \n") == fingerprint("hello world")
    assert fingerprint("Гамбург") != fingerprint("Берлин")


def test_legacy_fingerprint_preserves_old_digest():
    # Texts without ё/format/compatibility features are unchanged, so stored
    # proof keys keep resolving; settlement accepts either scheme.
    assert legacy_fingerprint("Hello World") == fingerprint("Hello World")
    assert legacy_fingerprint("Ёлка") != fingerprint("Ёлка")


def test_split_into_paragraphs_rejects_non_advancing_overlap():
    with pytest.raises(ValueError):
        split_into_paragraphs("x" * 5000, max_len=100, overlap=100)
    with pytest.raises(ValueError):
        split_into_paragraphs("x" * 5000, max_len=100, overlap=200)
    with pytest.raises(ValueError):
        split_into_paragraphs("x", max_len=0)
    parts = split_into_paragraphs("x" * 250, max_len=100, overlap=20)
    assert parts and all(len(p) <= 100 for p in parts)


def test_semantic_chunks_and_truncate_validate_bounds():
    with pytest.raises(ValueError):
        split_into_semantic_chunks("x" * 100, max_chunk_size=0)
    with pytest.raises(ValueError):
        split_into_semantic_chunks("x" * 100, max_chunk_size=50, min_chunk_size=60)
    with pytest.raises(ValueError):
        truncate_text("hello world", -1)


def test_correction_requires_explicit_phrasing():
    for ordinary in [
        "Теперь я в Гамбурге",
        "теперь понятно",
        "Update: meeting at 5",
        "обновление программы вышло",
        "actually I like tea",
        "Это не ошибка, всё верно",
    ]:
        assert is_correction_text(ordinary) is False, ordinary
    for correction in [
        "Это ошибка: я в Гамбурге, не в Берлине",
        "Исправление: адрес другой",
        "На самом деле он не сотрудничает с ними",
        "Correction: the date is 15 December",
        "That was wrong, sorry",
    ]:
        assert is_correction_text(correction) is True, correction
