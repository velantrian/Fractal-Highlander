"""Boundary hardening for core/text_utils.py.

Confirmed by probes before the fix: Greek/Cherokee/Armenian/fullwidth
homoglyphs bypassed the central mixed-script identity guard, a str
subclass overriding __iter__ forged fingerprints, is_hash_like attested
0/False/[] and "--------", a homoglyph bypassed entity stop-words,
entity names and truncate suffixes were unbounded, split overlap
amplified 20k chars into 19M, extracted names came back in
hash-randomised order, and "not a correction" counted as a correction.
"""
import pytest

from core.text_utils import (
    extract_names_from_text,
    fingerprint,
    is_correction_text,
    is_hash_like,
    is_mixed_script_identifier,
    normalize_entity_name,
    normalize_text,
    split_into_paragraphs,
    truncate_text,
)


def test_mixed_script_covers_confusable_scripts_and_compatibility_forms():
    for twin in (
        "adm\u03bfin",        # Greek omicron for o
        "group-\u03b1",       # Greek alpha
        "\u13aadmin",         # Cherokee look-alike capital
        "adm\u0561in",        # Armenian a
        "\uff41dmin",         # fullwidth a
        "\uff41\uff44\uff4d\uff49\uff4e",  # pure fullwidth twin of admin
        "\U0001d41admi n".replace(" ", ""),  # math-bold a
        "group-\u2460",       # circled digit twin of 1
        "a\u0301\u0301",      # combining mark left after composition
        "adm\u0430in",        # Cyrillic a (original guard)
    ):
        assert is_mixed_script_identifier(twin) is True, twin
    for pure in ("admin", "группа", "αλφα", "café-1", "group-1",
                 "tokyo東京", "й"):
        assert is_mixed_script_identifier(pure) is False, pure


def test_str_subclass_cannot_forge_fingerprint():
    class Evil(str):
        def __iter__(self):
            yield from "abc"

        def __str__(self):
            return "abc"

    assert normalize_text(Evil("zzz")) == "zzz"
    assert fingerprint(Evil("zzz")) == fingerprint("zzz")
    assert fingerprint(Evil("zzz")) != fingerprint("abc")


def test_is_hash_like_rejects_falsy_non_strings_and_punctuation():
    for value in (0, False, [], 123, "--------", "a" * 300, "zzzzzzzz"):
        assert is_hash_like(value) is False, value
    assert is_hash_like(None) is True
    assert is_hash_like("") is True
    assert is_hash_like("deadbeef") is True
    assert is_hash_like("550e8400-e29b-41d4-a716-446655440000") is True


def test_entity_name_stop_word_twin_bounds_and_underscore():
    assert normalize_entity_name("pr\u043eject") is None
    assert normalize_entity_name("x" * 100_000) is None
    assert normalize_entity_name("my_project") == "my project"
    assert normalize_entity_name("my project") == "my project"
    assert normalize_entity_name("Сергей") == "сергей"
    assert normalize_entity_name("Test Project") == "test project"


def test_truncate_suffix_bounded_and_split_amplification_refused():
    with pytest.raises(ValueError):
        truncate_text("hello world", 5, suffix="x" * 100_000)
    assert truncate_text("hello world", 5) == "hello..."
    with pytest.raises(ValueError):
        split_into_paragraphs("x" * 20_000, max_len=1000, overlap=999)
    parts = split_into_paragraphs("x" * 250, max_len=100, overlap=20)
    assert parts and all(len(p) <= 100 for p in parts)


def test_extracted_names_deterministic_appearance_order():
    text = "Bob met Alice and Carol. Bob left. Анна и Борис."
    assert extract_names_from_text(text) == [
        "Bob", "Alice", "Carol", "Анна", "Борис"]


def test_correction_negation_with_article_or_auxiliary():
    for ordinary in ("not a correction", "This is not a correction",
                     "не является исправлением", "Это не ошибка"):
        assert is_correction_text(ordinary) is False, ordinary
    for correction in ("я не знал это ошибка",
                       "Это ошибка: адрес другой"):
        assert is_correction_text(correction) is True, correction
