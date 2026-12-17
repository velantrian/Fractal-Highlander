"""Lisu/Osage look-alikes must not hide meaning.

The shared seen-text fold covered exotic Latin, extended Cyrillic,
Greek/Coptic and Armenian/Cherokee/Georgian twins, but the
Lisu/Osage skeleton stayed open (journal remainder, 2026-12-16):
evidence reading "plꓮnned 450 answers" (Lisu A), "nꓳt ..." (Lisu O),
"pꓲanned ..." (Lisu I, the vertical stroke) or "n𐓂t ..." (Osage
capital O) rendered as a plan/negation to the reader while the
verifier confirmed the positive answer, and "ꓢend", "ꓓelete",
"passwꓳrd", "pꓮy" routed fast and unchecked.

Mappings are the Lisu/Osage entries of the Unicode UTS #39
confusables groups for Latin letters (checked 2026-12-16 on the
Unicode Utilities Confusables tool): Lisu states A-Z except Q, plus
ꓒ -> d; Osage states only O/R/U capitals and o/u small letters.
The Lisu I group is headed by digit 1 and also contains Latin I/l,
and the Lisu/Osage O group is headed by digit 0 and also contains
Latin O: those fold to the letter of their group (l / O), never to
the digit, so a quantity is never rewritten. Osage ꓒ-like ZA
(U+104D2) is confusable only with digit 7 and stays unfolded, as do
Lisu tone letters (punctuation prototypes), rotated Lisu letters
UTS #39 does not list, and U+11FB0 LISU LETTER YHA (turned Y,
confuse: none).
"""
import pytest

from core.adaptive_answer import AnswerStatus, Route, classify
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.text_utils import fold_seen_lookalikes

ANSWER = "450 answers in canon"


def abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("evidence", [
    "pl\ua4eenned 450 answers in canon",    # Lisu A in planned
    "n\ua4f3t 450 answers in canon",        # Lisu O in not
    "m\ua4f3re than 450 answers in canon",  # Lisu O in more
    "p\ua4f2anned 450 answers in canon",    # Lisu I stroke in planned
    "n\ua4f0ver 450 answers in canon",      # Lisu E in never
    "\ua4e0ot 450 answers in canon",        # Lisu NA (N) in Not
    "n\U000104c2t 450 answers in canon",    # Osage capital O in not
    "m\U000104eat than 450 answers in canon",  # guard below
])
def test_lisu_osage_qualifier_abstains(evidence):
    if "\U000104ea" in evidence:
        # Osage small o states o, so this reads "moat": no qualifier
        # is hidden and the number+anchor confirmation is honest.
        status, _snippets, _ = verify_against_evidence(ANSWER, evidence)
        assert status is AnswerStatus.CONFIRMED
        return
    abstains(ANSWER, evidence)
    result = verify_with_derivation(ANSWER, evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_lookalike_anchor_confirms_when_it_agrees():
    # The same fold on both sides: a Lisu/Osage anchor word is the
    # word it renders as, so honest evidence still confirms.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 \ua4eenswers in canon")  # Lisu A in answers
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 answers in can\U000104ean")  # Osage small o
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        "450 \ua4eenswers in canon", ANSWER)
    assert status is AnswerStatus.CONFIRMED


def test_digit_tone_and_unlisted_targets_stay_distinct():
    # Osage capital ZA is confusable only with digit 7; folding it
    # to a letter (or the reverse) would rewrite a quantity.
    assert fold_seen_lookalikes("\U000104d2") == "\U000104d2"
    # Lisu tone letters carry punctuation prototypes, not letters.
    assert fold_seen_lookalikes("\ua4f8\ua4f9\ua4fd") == "\ua4f8\ua4f9\ua4fd"
    # Rotated/unlisted Lisu letters are not guessed.
    assert fold_seen_lookalikes("\ua4d5") == "\ua4d5"  # THA, up tack
    assert fold_seen_lookalikes("\ua4e4") == "\ua4e4"  # ZA
    assert fold_seen_lookalikes("\ua4ef") == "\ua4ef"  # AE
    # Turned Y (Lisu Supplement) is not the plain letter.
    assert fold_seen_lookalikes("\U00011fb0") == "\U00011fb0"
    # A quantity beside a folded letter is not rewritten into one.
    assert fold_seen_lookalikes("45\ua4f3") == "45O"
    assert fold_seen_lookalikes("45\ua4f2") == "45l"


@pytest.mark.parametrize("query", [
    "\ua4e2end the email",         # Lisu SA (S) in send
    "\ua4d3elete the file",        # Lisu DA (D) in delete
    "\ua4d2elete the file",        # Lisu PHA (d) in delete
    "de\ua4f2ete the file",        # Lisu I stroke (l) in delete
    "\ua4d4ransfer money",         # Lisu TA (T) in transfer
    "t\U000104b4ansfer money",     # Osage BRA (R) in transfer
    "\ua4d0uy this",               # Lisu BA (B) in buy
    "b\U000104ceu this",           # guard below: reads bUu, no verb
])
def test_lookalike_risk_verb_routes_deep(query):
    if "\U000104ce" in query:
        # Osage capital U states U, so "bUu" is not the verb and
        # stays a plain query; the fold must not invent a verb.
        assert classify(query).route is not Route.DEEP_FIRST
        return
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "p\ua4eey 100 euros",          # Lisu A in pay
    "passw\ua4f3rd please",        # Lisu O in password
    "passw\U000104c2rd please",    # Osage capital O in password
    "passw\U000104eard please",    # Osage small o in password
])
def test_lookalike_money_and_secret_route_deep(query):
    assert classify(query).route is Route.DEEP_FIRST


def test_plain_queries_stay_fast():
    assert classify("расскажи про погоду").route is Route.FAST
    assert classify("what is the capital of France").route is Route.FAST
    # Ordinary Lisu words gain no Latin verb by folding:
    # ꓡꓲ-ꓢꓴ reads LI-SU and stays a plain query.
    assert classify("\ua4e1\ua4f2-\ua4e2\ua4f4").route is Route.FAST


def test_fold_states_seen_letters_only():
    # Lisu A-Z except Q (UTS #39 groups), in alphabet order.
    lisu = ("\ua4ee\ua4d0\ua4da\ua4d3\ua4f0\ua4dd\ua4d6\ua4e7"
            "\ua4d9\ua4d7\ua4e1\ua4df\ua4e0\ua4f3\ua4d1"
            "\ua4e3\ua4e2\ua4d4\ua4f4\ua4e6\ua4ea\ua4eb\ua4ec\ua4dc")
    # I is the stroke letter, stated as l (its group letter).
    assert fold_seen_lookalikes("\ua4f2") == "l"
    assert fold_seen_lookalikes(lisu) == "ABCDEFGH" + "JKLMNO" + "PRSTUV" + "WXYZ"
    assert fold_seen_lookalikes("\ua4d2") == "d"  # Lisu PHA
    # Osage states only these Latin letters.
    assert fold_seen_lookalikes(
        "\U000104c2\U000104b4\U000104ce\U000104ea\U000104f6") == "ORUou"
    # Plain Latin/Cyrillic and quantities are untouched.
    assert fold_seen_lookalikes("450 ответов") == "450 ответов"
    assert fold_seen_lookalikes("10\u00b2") == "10\u00b2"
