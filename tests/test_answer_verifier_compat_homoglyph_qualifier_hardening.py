"""Compat-letter / homoglyph qualifiers must not hide from the verifier.

Evidence reading "ｎｏｔ 450 answers" (fullwidth), "𝐧𝐨𝐭 ..." (math
bold), "ⓝⓞⓣ ..." (circled) or "nоt ..." (Cyrillic о) renders as a
negation to the reader, but the tokeniser saw no qualifier word, so
the positive answer confirmed against negated/planned/bounded
evidence (2026-12-16). The checked text must be the seen text:
compatibility letters fold to the letters they imitate and a
mixed-script word folds to the known label it spells, on both sides.
Numeric glyphs (½, 10², fullwidth digits) stay distinct claims.
"""
import pytest

from core.answer_verifier import extract_claims, verify_against_evidence
from core.adaptive_answer import AnswerStatus

ANSWER = "450 answers in canon"
ANSWER_RU = "450 ответов в каноне"


def abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("evidence", [
    "\uff4e\uff4f\uff54 450 answers in canon",          # fullwidth not
    "\U0001d427\U0001d428\U0001d42d 450 answers in canon",  # math bold not
    "\u24dd\u24de\u24e3 450 answers in canon",          # circled not
    "n\u043et 450 answers in canon",                    # Cyrillic о in not
    "n\u03bft 450 answers in canon",                    # Greek omicron in not
    "n\u2c9ft 450 answers in canon",                    # Coptic o in not
    "\uff50\uff4c\uff41\uff4e\uff4e\uff45\uff44 450 answers in canon",
    "p\u043banne\u0434 450 answers in canon".replace("\u043b", "l")
    .replace("\u0434", "d"),                            # Cyrillic а in planned
    "\uff4d\uff4f\uff52\uff45 than 450 answers in canon",  # fullwidth more
    "m\u043ere than 450 answers in canon",              # Cyrillic о in more
])
def test_hidden_english_qualifier_abstains(evidence):
    abstains(ANSWER, evidence)


@pytest.mark.parametrize("evidence", [
    "\u043de 450 \u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",      # н + Latin e
    "\u0431o\u043b\u044c\u0448\u0435 450 "
    "\u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",      # Latin o in больше
    "\u0434o 450 \u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",      # Latin o in до
])
def test_hidden_russian_qualifier_abstains(evidence):
    abstains(ANSWER_RU, evidence)


def test_compat_letters_confirm_when_they_agree():
    # The same fold on both sides: a fullwidth anchor word is the
    # word it renders as, so honest evidence still confirms.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 \uff41\uff4e\uff53\uff57\uff45\uff52\uff53 "
                "in canon")
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        "450 files in canon", "450 \ufb01les in canon")  # ﬁ ligature
    assert status is AnswerStatus.CONFIRMED


def test_numeric_glyphs_stay_distinct():
    # Folding letters must not fold quantities: 10² is not 102 and
    # fullwidth digits are not plain digits.
    abstains("10\u00b2 answers in canon", "102 answers in canon")
    abstains(ANSWER, "\uff14\uff15\uff10 answers in canon")
    abstains("\uff14\uff15\uff10 answers in canon",
             "450 answers in canon")


def test_fullwidth_textual_date_stays_one_claim():
    claims = extract_claims(
        "1 \uff4a\uff41\uff4e\uff55\uff41\uff52\uff59 2026")
    assert len(claims) == 1
    abstains("1 \uff4a\uff41\uff4e\uff55\uff41\uff52\uff59 2026 "
             "answers in canon",
             "2026 january 1 answers in canon")
