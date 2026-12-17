"""Exotic Latin / extended-Cyrillic look-alikes must not hide meaning.

The identifier guard already refuses small-capital and IPA twins
(``velɑn`` beside ``velan``), but the seen-text folds lagged behind:
evidence reading "nᴏt 450 answers" (small-capital O), "nɔt ..."
(IPA open O), "mᴏre than ..." or "plɑnned ..." rendered as a
negation/bound/plan to the reader while the verifier tokeniser saw
no qualifier and confirmed the positive answer (2026-12-16). The
same twins hid risk verbs and secrets from routing: "dᴇlete",
"ᴘay", "passwᴏrd", "ѕend" (Cyrillic dze) and Greek/Coptic twins
("passwοrd") all routed fast and unchecked. One shared fold in
core.text_utils now states the letter each look-alike renders as,
on both sides of every check; numeric glyphs stay distinct.
"""
import pytest

from core.adaptive_answer import AnswerStatus, Route, classify
from core.answer_verifier import extract_claims, verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.text_utils import fold_seen_lookalikes

ANSWER = "450 answers in canon"


def abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("evidence", [
    "n\u1d0ft 450 answers in canon",            # small-capital O in not
    "\u0274\u1d0f\u1d1b 450 answers in canon",  # small-cap N/O/T
    "n\u0254t 450 answers in canon",            # IPA open O in not
    "n\u0275t 450 answers in canon",            # IPA barred O in not
    "m\u1d0fre than 450 answers in canon",      # small-capital O in more
    "m\u0254re than 450 answers in canon",      # IPA open O in more
    "pl\u0251nned 450 answers in canon",        # IPA alpha in planned
    "\u1d18lanned 450 answers in canon",        # small-capital P
    "plann\u0259d 450 answers in canon",        # schwa in planned
])
def test_exotic_latin_qualifier_abstains(evidence):
    abstains(ANSWER, evidence)
    result = verify_with_derivation(ANSWER, evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_lookalike_anchor_confirms_when_it_agrees():
    # The same fold on both sides: a small-capital anchor word is the
    # word it renders as, so honest evidence still confirms.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 \u1d00nswers in canon")
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        "450 \u1d00nswers in canon", ANSWER)
    assert status is AnswerStatus.CONFIRMED


def test_numeric_glyphs_stay_distinct_under_lookalike_fold():
    abstains("10\u00b2 answers in canon", "102 answers in canon")
    abstains(ANSWER, "\uff14\uff15\uff10 answers in canon")


def test_small_capital_textual_date_stays_one_claim():
    claims = extract_claims("1 \u1d0a\u1d00nuary 2026")
    assert len(claims) == 1


@pytest.mark.parametrize("query", [
    "d\u1d07lete the file",        # small-capital E
    "dele\u1d1b\u1d07 the file",   # small-capital T/E
    "del\u0259te the file",        # schwa
    "\u0455end the email",         # Cyrillic dze for s
    "\u0456nstall the package",    # Cyrillic dotted i for i
    "de\u0458ete the file",        # Cyrillic je hides nothing alone
    "s\u1d07nd the email",         # small-capital E in send
])
def test_lookalike_risk_verb_routes_deep(query):
    if "de\u0458ete" in query:
        # ј renders as j, not l: "dejete" is not the verb; it must
        # simply not crash routing and stays a plain query.
        assert classify(query).route is Route.FAST
        return
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "\u1d18ay 100 euros",          # small-capital P in pay
    "p\u0251y 100 euros",          # IPA alpha in pay
])
def test_lookalike_money_verb_routes_deep(query):
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "p\u1d00ssword please",        # small-capital A
    "passw\u1d0frd please",        # small-capital O
    "passw\u03bfrd please",        # Greek omicron
    "passw\u2c9frd please",        # Coptic o
])
def test_lookalike_secret_routes_deep(query):
    assert classify(query).route is Route.DEEP_FIRST


def test_plain_queries_stay_fast():
    assert classify("расскажи про погоду").route is Route.FAST
    assert classify("what is the capital of France").route is Route.FAST


def test_fold_states_seen_letters_only():
    assert fold_seen_lookalikes("n\u1d0ft") == "not"
    assert fold_seen_lookalikes("vel\u0251n") == "velan"
    assert fold_seen_lookalikes("\u0455end") == "send"
    # Plain Latin/Cyrillic and quantities are untouched.
    assert fold_seen_lookalikes("450 ответов") == "450 ответов"
    assert fold_seen_lookalikes("10\u00b2") == "10\u00b2"
