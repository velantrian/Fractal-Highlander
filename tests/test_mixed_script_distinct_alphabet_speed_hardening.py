"""Distinct-alphabet speed slice for the mixed-script identifier guard.

Verdicts are per-character properties, so scanning distinct
characters (with the decomposition verdict cached) must give exactly
the old answers — including canonical twins (Kelvin/Angstrom),
compatibility forms, Mc-virama, leftover combining marks and
honest single-script ids — while a long Cyrillic id costs its
alphabet, not its length (dedupe paid ~429us of 646us here).
"""
import time

from core.text_utils import (
    has_mixed_confusable_scripts,
    is_mixed_script_identifier,
)


def test_honest_single_script_ids_stay_legal():
    assert not is_mixed_script_identifier("абвгдежзийклмноп" * 32)
    assert not is_mixed_script_identifier("velan-1_x.y")
    assert not is_mixed_script_identifier("й")          # composed
    assert not is_mixed_script_identifier("и\u0306")    # composes away
    assert not is_mixed_script_identifier("café")
    assert not has_mixed_confusable_scripts("кот")


def test_twins_still_refused():
    assert is_mixed_script_identifier("velan" + "а" * 10)   # Cyrillic а
    assert is_mixed_script_identifier("\u212aelvin")        # Kelvin sign
    assert is_mixed_script_identifier("\u212bngstrom")      # Angstrom
    assert is_mixed_script_identifier("\uff56elan")         # fullwidth v
    assert is_mixed_script_identifier("velan\ua9c0")        # Mc virama
    assert is_mixed_script_identifier("velan\u20d0")        # leftover Mn
    assert is_mixed_script_identifier("velan\u0344")        # NFKC -> 2 Mn
    assert has_mixed_confusable_scripts("kot\u043e")        # Cyrillic о


def test_long_cyrillic_id_costs_alphabet_not_length():
    ident = "абвгдежзийклмноп" * 32  # 512 chars, 16 distinct
    is_mixed_script_identifier(ident)  # warm the verdict cache
    start = time.perf_counter()
    for _ in range(2000):
        assert not is_mixed_script_identifier(ident)
    per_call_us = (time.perf_counter() - start) / 2000 * 1e6
    # Was ~237us before the distinct-alphabet slice; generous bound
    # for loaded parallel cycles, still far under the old cost.
    assert per_call_us < 180, per_call_us
