"""Deseret/Runic/Tifinagh look-alikes must not hide meaning.

The shared seen-text fold covered exotic Latin, extended Cyrillic,
Greek/Coptic, Armenian/Cherokee/Georgian and Lisu/Osage twins, but
Deseret/Runic/Tifinagh stayed open (classified 2026-12-16 against
Unicode UTS #39 confusables.txt v18.0.0; Shavian and Glagolitic have
no Latin-letter entries there): evidence reading "n𐐬t ..." (Deseret
small long O), "nⵔt ..." (Tifinagh YAR), "nⴹver ..." (Tifinagh YADD)
or "pᛁanned ..." (Runic ISAZ) rendered as a negation/plan to the
reader while the verifier confirmed the positive answer, "𐐠end",
"passw𐐬rd", "deᛁete" routed fast and unchecked, and "vel𐐬n" minted
a parallel identifier beside "velan".

Only UTS #39 entries whose target is a plain Latin letter, or a
letter this fold already states (Deseret VEE -> ɞ -> e, ETH -> ʟ -> l,
EM -> ɔ -> o, KAY -> ɷ -> o), are folded. Turned/reversed/open
targets (Deseret ESH -> turned alpha, ENG -> reversed N, LONG E ->
open E; Tifinagh YADDH -> reversed E, YI -> esh, YAD -> turned V),
stroked targets (Tifinagh YAB/YAH -> O with stroke), the Cyrillic
target (Deseret ENG capital -> И), thorn/psi/delta targets and
punctuation/digit targets are not folded or guessed.
"""
import pytest

from core.adaptive_answer import AnswerStatus, Route, classify
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.text_utils import fold_seen_lookalikes, is_mixed_script_identifier

ANSWER = "450 answers in canon"


def abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("evidence", [
    "n\U0001042ct 450 answers in canon",   # Deseret small long O in not
    "n\U00010404t 450 answers in canon",   # Deseret capital long O in not
    "m\U0001044bre than 450 answers in canon",  # Deseret EM (o) in more
    "n\u2d54t 450 answers in canon",       # Tifinagh YAR (O) in not
    "n\u2d39ver 450 answers in canon",     # Tifinagh YADD (E) in never
    "p\u16c1anned 450 answers in canon",   # Runic ISAZ (l) in planned
    "p\u16d0anned 450 answers in canon",   # Runic short-twig TYR (l)
    "p\u2d4aanned 450 answers in canon",   # Tifinagh YAZH (l) in planned
])
def test_qualifier_abstains(evidence):
    abstains(ANSWER, evidence)
    result = verify_with_derivation(ANSWER, evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_lookalike_anchor_confirms_when_it_agrees():
    # The same fold on both sides: an anchor word spelled with a
    # Deseret/Tifinagh twin is the word it renders as.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 answers in \U0001043danon")  # Deseret CHEE (c)
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 answers in can\u2d54n")      # Tifinagh YAR (O)
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        "450 answers in \U0001043danon", ANSWER)
    assert status is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("query", [
    "\U00010420end the email",        # Deseret capital ZHEE (S) in send
    "\U00010448end the email",        # Deseret small ZHEE (s) in send
    "de\u16c1ete the file",           # Runic ISAZ (l) in delete
    "de\u2d4fete the file",           # Tifinagh YAN (l) in delete
    "\U00010415ancel the payment",    # Deseret capital CHEE (C) in cancel
    "passw\U0001042crd please",       # Deseret small long O in password
    "passw\u2d54rd please",           # Tifinagh YAR (O) in password
    "p\u2d39y 100 euros",             # Tifinagh YADD (E) in pay -> pEy
    "\u16d6ore than 5",               # guard below: reads More, no verb
])
def test_lookalike_risk_routes_deep(query):
    if query.startswith("\u16d6"):
        # Runic EHWAZ states M, so "More than 5" is a plain query;
        # the fold must not invent a risk verb.
        assert fold_seen_lookalikes(query) == "More than 5"
        assert classify(query).route is not Route.DEEP_FIRST
        return
    if query.startswith("p\u2d39"):
        # "pEy" is not the verb pay: case is stated honestly, so the
        # money amount alone must still not route fast unchecked.
        assert fold_seen_lookalikes(query) == "pEy 100 euros"
        assert classify(query).route is not Route.FAST
        return
    assert classify(query).route is Route.DEEP_FIRST


def test_fold_states_only_plain_or_already_stated_targets():
    assert fold_seen_lookalikes(
        "\U0001043d\U00010415\U00010442\U0001041b\U00010443"
        "\U0001042c\U00010404\U0001044b\U0001043f\U00010448\U00010420"
    ) == "cCeLloOoosS"
    assert fold_seen_lookalikes("\u16d5\u16c1\u16d0\u16d6\u16b7") == "KllMX"
    assert fold_seen_lookalikes(
        "\u2d39\u2d4a\u2d4f\u2d54\u2d55\u2d38\u2d5d") == "EllOQVX"
    # Turned/reversed/open/stroked/Cyrillic/thorn targets stay distinct.
    for glyph in ("\U0001041f", "\U0001044d", "\U00010401", "\U00010423",
                  "\U00010425", "\U00010411", "\u2d3a", "\u2d49", "\u2d37",
                  "\u2d31", "\u2d41", "\u16a6", "\u16d8", "\u2d60"):
        assert fold_seen_lookalikes(glyph) == glyph
    # A quantity beside a folded letter is not rewritten into one.
    assert fold_seen_lookalikes("45\U0001042c") == "45o"
    assert fold_seen_lookalikes("45\u16c1") == "45l"


@pytest.mark.parametrize("glyph", [
    "\U0001042c", "\U00010420", "\u16c1", "\u16d6", "\u2d54", "\u2d39",
])
def test_mixed_identifier_refused_pure_stays_valid(glyph):
    assert is_mixed_script_identifier("vel" + glyph + "n") is True
    assert is_mixed_script_identifier(glyph + "velan") is True
    assert is_mixed_script_identifier("вел" + glyph + "н") is True


def test_pure_script_identifiers_stay_valid():
    assert is_mixed_script_identifier("\U00010400\U00010428\U0001042c") is False
    assert is_mixed_script_identifier("\u16a0\u16a2\u16a6") is False
    assert is_mixed_script_identifier("\u2d30\u2d31\u2d54") is False
    assert is_mixed_script_identifier("velan") is False
