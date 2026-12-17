"""Bound-comparator and degree-qualifier drops must abstain (2026-12-17).

Extended scope probe (16 cases, 3 holes): "at least 5 improved after
treatment" confirmed the widened "5 improved after treatment" because
the surviving temporal comparator "after" masked the comparator-vanish
check ("at most" was caught only via quant:many); "mainly" / «в
основном» had no critical token at all. A bound may still narrow to
one of two bounds, but dropping the only bound abstains.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("At least 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("At most 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("More than 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("Как минимум 5 пациентов выздоровели после лечения.",
     "5 пациентов выздоровели после лечения."),
    ("Не менее 5 пациентов выздоровели после лечения.",
     "5 пациентов выздоровели после лечения."),
    ("The drug works mainly in adults.", "The drug works in adults."),
    ("The drug works predominantly in adults.",
     "The drug works in adults."),
    ("Препарат работает в основном у взрослых.",
     "Препарат работает у взрослых."),
    ("Препарат работает преимущественно у взрослых.",
     "Препарат работает у взрослых."),
    # Invented degree qualifier narrows beyond the source.
    ("The drug works in adults.", "The drug works mainly in adults."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_bound_or_degree_drop_abstains(source, answer):
    res = verdict(source, answer)
    assert res.status == "UNKNOWN"
    assert res.verified_source_ids == ()


KEPT = [
    ("At least 5 patients improved after treatment.",
     "At least 5 patients improved after treatment."),
    ("The drug works mainly in adults.",
     "The drug works mainly in adults."),
    ("Препарат работает в основном у взрослых.",
     "Препарат работает в основном у взрослых."),
    ("Paris is the capital city of France.",
     "Paris is the capital of France."),
]


@pytest.mark.parametrize("source,answer", KEPT)
def test_bound_or_degree_kept_still_confirms(source, answer):
    res = verdict(source, answer)
    assert res.status == "CONFIRMED"
    assert res.verified_source_ids == ("s1",)
