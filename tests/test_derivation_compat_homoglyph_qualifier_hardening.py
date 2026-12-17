"""Derivation verifier must check the seen text, like the literal one.

The literal verifier learned on 2026-12-16 that compat letters and
homoglyphs state the word they render as ("ｎｏｔ", "nоt", "нe") and
that numeric glyphs stay distinct quantities (４５０ is not 450,
10² is not 102).  The derivation layer still normalised with full
NFKC and no homoglyph fold, so a homoglyph negation hid from its
qualifier signature and fullwidth/superscript quantities folded into
plain ones -- both confirmed a positive claim against negated or
different-quantity evidence through anchored paraphrase.  Bound
vocabulary also diverged: the literal verifier knew "under" but not
"below"/"above"/"ниже"/"выше", so those bounds confirmed plain
claims.  Negated arithmetic operands were recomputed as exact.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation

ANSWER = "450 answers in canon"
ANSWER_RU = "450 ответов в каноне"


@pytest.mark.parametrize("evidence", [
    "n\u043et 450 answers in canon",        # Cyrillic о in not
    "n\u03bft 450 answers in canon",        # Greek omicron in not
    "m\u043ere than 450 answers in canon",  # Cyrillic о in more
    "pl\u0430nned 450 answers in canon",    # Cyrillic а in planned
    "b\u0435low 450 answers in canon",      # Cyrillic е in below
    "below 450 answers in canon",
    "above 450 answers in canon",
])
def test_derivation_hidden_qualifier_abstains(evidence):
    assert not verify_with_derivation(ANSWER, evidence).confirmed


@pytest.mark.parametrize("evidence", [
    "\u043de 450 \u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",          # н + Latin e
    "\u0431o\u043b\u044c\u0448\u0435 450 "
    "\u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",          # Latin o in больше
    "\u043d\u0438\u0436e 450 \u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",          # Latin e in ниже
    "\u043d\u0438\u0436\u0435 450 \u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",          # plain ниже
    "\u0432\u044b\u0448\u0435 450 \u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
    "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435",          # plain выше
])
def test_derivation_hidden_russian_qualifier_abstains(evidence):
    assert not verify_with_derivation(ANSWER_RU, evidence).confirmed


@pytest.mark.parametrize("claim,evidence", [
    (ANSWER, "\uff14\uff15\uff10 answers in canon"),   # fullwidth digits
    ("\uff14\uff15\uff10 answers in canon", ANSWER),
    ("10\u00b2 answers in canon", "102 answers in canon"),
    ("102 answers in canon", "10\u00b2 answers in canon"),
])
def test_derivation_numeric_glyphs_stay_distinct(claim, evidence):
    assert not verify_with_derivation(claim, evidence).confirmed


@pytest.mark.parametrize("answer,evidence", [
    (ANSWER, "below 450 answers in canon"),
    (ANSWER, "above 450 answers in canon"),
    (ANSWER_RU, "\u043d\u0438\u0436\u0435 450 "
                "\u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
                "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435"),
    (ANSWER_RU, "\u0432\u044b\u0448\u0435 450 "
                "\u043e\u0442\u0432\u0435\u0442\u043e\u0432 "
                "\u0432 \u043a\u0430\u043d\u043e\u043d\u0435"),
])
def test_literal_bound_vocabulary_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("evidence", [
    "Alpha reserve not 10 euros\nAlpha reserve 20 euros",
    "Alpha reserve n\u043et 10 euros\nAlpha reserve 20 euros",
    "Alpha reserve more than 10 euros\nAlpha reserve 20 euros",
    "Alpha reserve planned 10 euros\nAlpha reserve 20 euros",
])
def test_qualified_operand_is_not_exact(evidence):
    assert not verify_with_derivation(
        "Alpha total 30 euros", evidence).confirmed


def test_qualified_date_is_not_exact():
    evidence = ("Alpha starts not 2027-01-01.\n"
                "Alpha ends 2027-01-11.")
    assert not verify_with_derivation(
        "The Alpha duration is 10 days.", evidence).confirmed


def test_honest_seen_text_still_confirms():
    # Compat letters fold on both sides, so agreeing evidence in
    # fullwidth/ligature spelling is the word it renders as.
    assert verify_with_derivation(
        ANSWER, "450 \uff41\uff4e\uff53\uff57\uff45\uff52\uff53 "
                "in canon").confirmed
    assert verify_with_derivation(
        "450 files in canon", "450 \ufb01les in canon").confirmed
    assert verify_with_derivation(
        "Alpha total 30 euros",
        "Alpha reserve 10 euros\nAlpha reserve 20 euros").confirmed
    status, _snippets, _ = verify_against_evidence(
        "below 450 answers in canon", "below 450 answers in canon")
    assert status is AnswerStatus.CONFIRMED
