"""Warang/Vai/Bamum/Miao/Canadian look-alikes must not hide meaning.

The shared seen-text fold covered exotic Latin, extended Cyrillic,
Greek/Coptic, Armenian/Cherokee/Georgian, Lisu/Osage and
Deseret/Runic/Tifinagh twins, but these five scripts stayed open --
an earlier scan had classified Warang Citi / Vai / Bamum / Miao as
distinct shapes with no Latin twins, which Unicode UTS #39
confusables.txt v18.0.0 contradicts: evidence reading "n𑣈t ..."
(Warang small E rendering o), "pꕯanned ..." (Vai NA rendering l),
"pl𖽀nned ..." (Miao ZZYA rendering A) or "aᑲove ..." (Canadian KA
rendering b) rendered as a negation/plan/bound to the reader while
the verifier confirmed the positive answer, "ꕶend", "deꕯete",
"passw𑣈rd" routed fast and unchecked, and "vel𑣈n" minted a
parallel identifier beside "velan" (probed 2026-12-16).

Only UTS #39 entries whose source is a letter and whose target is a
plain Latin letter are folded, plus open-E targets stated as E (the
Cherokee precedent: Vai FEENG and Miao NYHA -> Ɛ -> E). Digit and
number glyphs (Warang DIGIT ZERO -> O, DIGIT NINE -> C), punctuation
(Canadian FULL STOP -> x, CHI SIGN -> X), multi-codepoint targets
(Vai SEE -> lll, Bamum U -> o + macrons, Canadian KAA -> b + dot),
turned/stroked/delta/gamma/omega/thorn targets and letters UTS #39
does not list are not folded or guessed.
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
    "n\U000118c8t 450 answers in canon",   # Warang small E (o) in not
    "n\U000118a6ver 450 answers in canon",  # Warang capital II (E) in never
    "p\ua56fanned 450 answers in canon",   # Vai NA (l) in planned
    "pl\U00016f40nned 450 answers in canon",  # Miao ZZYA (A) in planned
    "a\u1472ove 450 answers in canon",     # Canadian KA (b) in above
    "mo\U00016a19e than 450 answers in canon",  # Bamum NU (r) in more
    "n\ua5cbt 450 answers in canon",       # Vai TO (E): nEt, no qualifier
])
def test_qualifier_abstains(evidence):
    if evidence.startswith("n\ua5cb"):
        # Case is stated honestly: "nEt" is not the word not, so the
        # fold must not invent a negation out of a capital twin.
        assert fold_seen_lookalikes(evidence).startswith("nEt ")
        return
    abstains(ANSWER, evidence)
    result = verify_with_derivation(ANSWER, evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_lookalike_anchor_confirms_when_it_agrees():
    # The same fold on both sides: an anchor word spelled with a
    # Warang/Canadian twin is the word it renders as.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, "450 answers in can\U000118c8n")  # Warang small E (o)
    assert status is AnswerStatus.CONFIRMED
    status, _snippets, _ = verify_against_evidence(
        "450 answers in can\U000118c8n", ANSWER)
    assert status is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("query", [
    "\ua576end the email",          # Vai POO (S) in send
    "de\ua56fete the file",         # Vai NA (l) in delete
    "passw\U000118c8rd please",     # Warang small E (o) in password
    "\U00016f3aend the email",      # Miao SA (S) in send
    "cance\U000118a3 payment",      # Warang capital YU (L) in cancel
    "\ua50bransfer money",          # Vai GBEE (T) in transfer
    "transfe\U00016a19 money",      # Bamum NU (r) in transfer
    "\u146felete the file",         # Canadian KO (d) in delete
])
def test_lookalike_risk_routes_deep(query):
    assert classify(query).route is Route.DEEP_FIRST


def test_capital_twin_does_not_invent_a_secret():
    # Canadian TE renders U, so this reads "passwUrd", not "password":
    # the fold states the letter honestly and routing matches the
    # plain spelling, neither hiding nor inventing the secret word.
    assert fold_seen_lookalikes("passw\u144crd") == "passwUrd"
    assert classify("passw\u144crd please").route \
        is classify("passwUrd please").route


def test_fold_states_only_plain_letter_targets():
    # Warang Citi letters.
    assert fold_seen_lookalikes(
        "\U000118a6\U000118ae\U000118c2\U000118a2\U000118c3\U000118a3"
        "\U000118b2\U000118c8\U000118d7\U000118b5\U000118c1\U000118bc"
        "\U000118d8\U000118b8\U000118c0\U000118a0\U000118c4\U000118dc"
        "\U000118a4\U000118a9"
    ) == "EEFFiLLooOsTuUvVyyYZ"
    # Vai syllables + FEENG (open E stated as E).
    assert fold_seen_lookalikes("\ua557\ua5cb\ua56f\ua576\ua50b\ua613") \
        == "BElSTE"
    # Bamum letters.
    assert fold_seen_lookalikes("\U00016a19\ua6df\ua6c9") == "rVZ"
    # Miao letters + NYHA (open E stated as E).
    assert fold_seen_lookalikes(
        "\U00016f40\U00016f28\U00016f16\U00016f35\U00016f3a\U00016f0a"
        "\U00016f42\U00016f08\U00016f43\U00016f2d"
    ) == "AlLRSTUVYE"
    # Canadian syllabics letters.
    assert fold_seen_lookalikes(
        "\u15c5\u1472\u15af\u15f7\u146f\u15de\u15ea\u15b4\u157c\u148d"
        "\u14aa\u15f0\U00011abe\u146d\u1587\u144c\u142f\u1541\u157d\U00011abc"
    ) == "AbbBdDDFHJLMNPRUVxxZ"
    # Digit/number/punctuation/multi/turned/delta targets stay distinct:
    # a quantity or a mark is never rewritten into a letter.
    for glyph in ("\U000118e0", "\U000118e9", "\U000118f2", "\u166e",
                  "\u166d", "\ua516", "\ua6a2", "\u1473", "\U00016f3d",
                  "\ua554", "\u1403", "\ua6ce", "\U000118ce", "\ua5cf"):
        assert fold_seen_lookalikes(glyph) == glyph
    assert fold_seen_lookalikes("45\U000118c8") == "45o"


@pytest.mark.parametrize("glyph", [
    "\U000118c8", "\ua56f", "\ua6df", "\U00016f42", "\u144c", "\U00011abe",
])
def test_mixed_identifier_refused(glyph):
    assert is_mixed_script_identifier("vel" + glyph + "n") is True
    assert is_mixed_script_identifier(glyph + "velan") is True
    assert is_mixed_script_identifier("вел" + glyph + "н") is True


def test_pure_script_identifiers_stay_valid():
    assert is_mixed_script_identifier("\U000118a0\U000118c8\U000118a4") is False
    assert is_mixed_script_identifier("\ua500\ua56f\ua576") is False
    assert is_mixed_script_identifier("\ua6a0\ua6df\ua6c9") is False
    assert is_mixed_script_identifier("\U00016f00\U00016f42\U00016f08") is False
    assert is_mixed_script_identifier("\u1401\u144c\u142f") is False
    assert is_mixed_script_identifier("velan") is False
