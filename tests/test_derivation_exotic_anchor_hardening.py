"""Mark-script/CJK subjects must anchor a derivation (2026-12-16).

The [a-zäöüßа-я] tokeniser saw no Hindi/Bengali/CJK subject at all,
so a bare number confirmed any line carrying it, a mixed Latin +
mark-script claim dropped the mark-script subject in both the
paraphrase and the inherited literal acceptance, and arithmetic
had no subject to anchor operands to.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation

C = AnswerStatus.CONFIRMED
U = AnswerStatus.UNKNOWN


@pytest.mark.parametrize("claim,evidence", [
    ("भाषा समूह में 100 लोग हैं", "Beta has 100 users"),
    ("বাংলা দলে 100 জন", "Beta has 100 users"),
    ("北京 有 100 人", "Beta has 100 users"),
    ("Alpha भाषा has 100 users", "Alpha has 100 users"),
    ("Київ має 100 мешканців", "Beta has 100 users"),
    ("भाषा total is 100", "Beta budget 40 euros\nBeta reserve 60 euros"),
    ("Alpha भाषा total is 100",
     "Alpha budget 40 euros\nAlpha reserve 60 euros"),
])
def test_exotic_subject_not_dropped(claim, evidence):
    assert verify_with_derivation(claim, evidence).status is U


@pytest.mark.parametrize("claim,evidence,method", [
    # Pure exotic honest claims confirm in the literal base layer
    # itself since 2026-12-16 (exotic anchors there), no longer only
    # via anchored_paraphrase inheritance.
    ("भाषा समूह में 100 लोग हैं", "100 लोग भाषा समूह में हैं",
     "literal"),
    ("北京 有 100 人", "北京 有 100 人", "literal"),
    ("Alpha भाषा has 100 users", "Alpha भाषा has 100 users", "literal"),
    ("Київ має 100 мешканців", "Київ має 100 мешканців", "literal"),
    ("भाषा total is 100",
     "भाषा budget 40 euros\nभाषा reserve 60 euros", "arithmetic"),
    # Visible-fragment words keep accent-fold behaviour.
    ("café has 100 seats", "cafe has 100 seats", "literal"),
    ("Alpha has 100 users", "Alpha has 100 users", "literal"),
])
def test_honest_exotic_still_confirms(claim, evidence, method):
    result = verify_with_derivation(claim, evidence)
    assert result.status is C
    assert result.method == method
