"""Conditional/adjusted/responder qualifier drops must abstain.

Regression (probe 2026-12-17, HOLES=6/18): "if taken daily /
provided that / assuming adherence / subject to approval, the
drug works after meals", RU «с поправкой на возраст смертность
снизилась» and «у ответивших пациентов препарат работает» all
CONFIRMED the widened bare claim, masked by surviving "after".
will/expected/estimated/adjusted EN/responders EN/если already
abstained. Fixed at the root in core/verifier.py: if/provided/
assuming/условии/предполагая/допуская joined scope:condition,
поправк* joined scope:adjusted, ответивших* joined
scope:analysis_population, and dir:approved joined the
exact-scope set (approval already had that pole).
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("If taken daily, the drug works after meals.",
     "The drug works after meals."),
    ("Provided that patients rest, recovery improves after treatment.",
     "Recovery improves after treatment."),
    ("Assuming adherence, the drug works after meals.",
     "The drug works after meals."),
    ("Subject to approval, the drug works after meals.",
     "The drug works after meals."),
    ("При условии отдыха восстановление улучшается после лечения.",
     "Восстановление улучшается после лечения."),
    ("С поправкой на возраст смертность снизилась после лечения.",
     "Смертность снизилась после лечения."),
    ("У ответивших пациентов препарат работает после еды.",
     "Препарат работает после еды."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_widened_extract_abstains(source, answer):
    assert _status(source, answer) == "UNKNOWN"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_kept_qualifier_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
