"""Armenian/Cherokee/Georgian look-alikes must not hide meaning.

The shared seen-text fold covered exotic Latin, extended Cyrillic and
Greek/Coptic twins, but the Armenian/Cherokee/Georgian skeleton stayed
open (journal remainder, 2026-12-16): evidence reading "nօt 450
answers" (Armenian oh), "ոot ..." (Armenian vo for n), "mօre than
...", "nჿt ..." (Georgian labial sign for o), "plᎪnned ..." (Cherokee
go for A) or "nᎬver ..." (Cherokee gv for E) rendered as a
negation/bound/plan to the reader while the verifier confirmed the
positive answer, and "passwօrd", "Ꮪend", "Ⴝend", "Ꭰelete", "Ꮲay"
routed fast and unchecked.

Mappings are the single-letter Latin targets of Unicode UTS #39
confusables.txt v18.0.0 for these three scripts (plus Cherokee small
letters whose target is a small capital the fold already states).
Digit targets (Cherokee Ꮞ -> 4, Armenian Յ -> 3) and multi-codepoint
targets (stroked Ꮎ -> O + stroke) are deliberately not folded: a
quantity must never become a different quantity, and a stroked glyph
is not the plain letter. Letters UTS #39 does not list (Georgian ო,
Armenian ե) stay unfolded rather than guessed.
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
    "n\u0585t 450 answers in canon",       # Armenian oh for o in not
    "\u0578ot 450 answers in canon",       # Armenian vo for n
    "\u057cot 450 answers in canon",       # Armenian ra for n
    "m\u0585re than 450 answers in canon",  # Armenian oh in more
    "n\u10fft 450 answers in canon",       # Georgian labial sign for o
    "m\u10ffre than 450 answers in canon",  # Georgian labial in more
    "pl\u13aanned 450 answers in canon",   # Cherokee go for A in planned
    "n\u13acver 450 answers in canon",     # Cherokee gv for E in never
    "\u13daot 450 answers in canon",       # Cherokee du (S) is not n: no-op guard below
])
def test_armenian_cherokee_georgian_qualifier_abstains(evidence):
    if evidence.startswith("\u13da"):
        # Ꮪ renders as S, so "Sot" hides no qualifier; it must simply
        # not confirm a claim it does not anchor either way. The
        # number+anchor still match, so confirmation is honest here.
        status, _snippets, _ = verify_against_evidence(ANSWER, evidence)
        assert status is AnswerStatus.CONFIRMED
        return
    abstains(ANSWER, evidence)
    result = verify_with_derivation(ANSWER, evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_lookalike_anchor_confirms_when_it_agrees():
    # The same fold on both sides: an Armenian/Cherokee anchor word is
    # the word it renders as, so honest evidence still confirms.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 \u13aanswers in canon")  # Cherokee A in answers
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        "450 \u13aanswers in canon", ANSWER)
    assert status is AnswerStatus.CONFIRMED


def test_digit_and_stroked_targets_stay_distinct():
    # Cherokee se renders as digit 4 in UTS #39; folding it to a
    # letter (or the reverse) would rewrite a quantity.
    assert fold_seen_lookalikes("\u13ce") == "\u13ce"
    assert fold_seen_lookalikes("\u0545") == "\u0545"  # Armenian yi -> 3
    # Stroked O (Cherokee na) is not the plain letter.
    assert fold_seen_lookalikes("\u13be") == "\u13be"
    # Letters UTS #39 does not list are not guessed.
    assert fold_seen_lookalikes("\u10dd") == "\u10dd"  # Georgian on
    assert fold_seen_lookalikes("\u0565") == "\u0565"  # Armenian ech


def test_cherokee_textual_date_stays_one_claim():
    claims = extract_claims("1 \u13ab\u13aanuary 2026")
    assert len(claims) == 1


@pytest.mark.parametrize("query", [
    "\u13a0elete the file",        # Cherokee a for D in delete
    "\u13e7elete the file",        # Cherokee tsu for d
    "\u13daend the email",         # Cherokee du for S in send
    "\u10bdend the email",         # Georgian char for S in send
    "\u10fdend the email",         # Georgian aen for S in send
    "\u054fend the email",         # Armenian tiwn for S in send
    "\uabaaend the email",         # Cherokee small du for s
    "\u13c2end the email",         # Cherokee ni is h: "hend", guard below
])
def test_lookalike_risk_verb_routes_deep(query):
    if query.startswith("\u13c2"):
        # Ꮒ renders as h, not s: "hend" is not the verb and stays a
        # plain query; the fold must not invent a risk verb.
        assert classify(query).route is not Route.DEEP_FIRST
        return
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "\u13e2ay 100 euros",          # Cherokee tlv for P in pay
    "pa\u10e7 100 euros",          # Georgian qar for y in pay
    "p\u0561y 100 euros",          # Armenian ayb is w: "pwy", guard below
])
def test_lookalike_money_verb_routes_deep(query):
    if "\u0561" in query:
        assert classify(query).route is not Route.DEEP_FIRST
        return
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "passw\u0585rd please",        # Armenian oh in password
    "passw\u10ffrd please",        # Georgian labial sign in password
    "p\u13aassword please",        # Cherokee go for A in password
    "passw\u0555rd please",        # Armenian capital oh for O
    "passw\u1cbfrd please",        # Georgian mtavruli labial for O
])
def test_lookalike_secret_routes_deep(query):
    assert classify(query).route is Route.DEEP_FIRST


def test_plain_queries_stay_fast():
    assert classify("расскажи про погоду").route is Route.FAST
    assert classify("what is the capital of France").route is Route.FAST
    # Ordinary Armenian/Georgian words gain no Latin verb by folding:
    # ոչ is Armenian "no", folding ո -> n alone must not route deep.
    assert classify("\u0578\u0579").route is not Route.DEEP_FIRST


def test_fold_states_seen_letters_only():
    # Armenian single-letter Latin targets (UTS #39 v18).
    assert fold_seen_lookalikes("n\u0585t") == "not"
    assert fold_seen_lookalikes("\u0578\u057c") == "nn"
    assert fold_seen_lookalikes("\u0584\u0581\u0570\u0582\u0575") == "fghij"
    assert fold_seen_lookalikes("\u0563\u0566\u057d\u0561") == "qquw"
    assert fold_seen_lookalikes("\u0555\u054f\u054d") == "OSU"
    # Cherokee capitals and small letters.
    assert fold_seen_lookalikes("\u13aa\u13f4\u13df\u13a0\u13ac") == "ABCDE"
    assert fold_seen_lookalikes("\u13c0\u13bb\u13ab\u13e6\u13de") == "GHJKL"
    assert fold_seen_lookalikes("\u13b7\u13e2\u13a1\u13d5\u13a2") == "MPRST"
    assert fold_seen_lookalikes("\u13d9\u13b3\u13a9\u13c3") == "VWYZ"
    assert fold_seen_lookalikes("\u13cf\u13e7\u13c2\u13a5") == "bdhi"
    assert fold_seen_lookalikes("\uab7a\u13fc\uabaf\uab70\uab7c") == "abcde"
    assert fold_seen_lookalikes("\uab90\uab8b\uab7b\uabb6\uabae") == "ghjkl"
    assert fold_seen_lookalikes("\uab87\uabb2\uab81\uabaa\uab72") == "mprst"
    assert fold_seen_lookalikes("\uaba9\uab83\uab93") == "vwz"
    # Georgian single-letter Latin targets.
    assert fold_seen_lookalikes("\u10b9\u10ff\u1cbf") == "hoO"
    assert fold_seen_lookalikes("\u10bd\u10fd\u1cbd\u10e7") == "SSSy"
    assert fold_seen_lookalikes("\u2d2d\u10cd") == "zZ"
    # Plain Latin/Cyrillic and quantities are untouched.
    assert fold_seen_lookalikes("450 ответов") == "450 ответов"
    assert fold_seen_lookalikes("10\u00b2") == "10\u00b2"
