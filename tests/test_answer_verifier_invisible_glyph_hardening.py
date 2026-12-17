"""answer_verifier invisible-glyph + numeric-glyph hardening (2026-12-15).

An invisible glyph inside a word split it for the tokeniser while
rendering identically: evidence reading "н<invisible>е 450" (visually
"не 450") confirmed the positive answer, "боль<invisible>ше" and
"450 ты<invisible>сяч" hid their qualifiers, and a negated quote
attribution confirmed the plain one. Numeric glyphs that are not
decimal digits (½, 10², Ⅻ, H₂O) extracted no claim at all, so an
invented fraction/exponent rode on a neighbouring true number.
"""
import pytest

from core.answer_verifier import extract_claims, verify_against_evidence

EVIDENCE = "В каноне 450 ответов."

INVISIBLES = [
    "\u2800",       # braille pattern blank
    "\ue000",       # private use (Co)
    "\U000f0000",   # private use, plane 15 (Co)
    "\u034f",       # combining grapheme joiner
    "\ufe0f",       # variation selector
    "\U000e0100",   # variation selector supplement
    "\u200d",       # zero width joiner (Cf)
    "\u202e",       # bidi override (Cf)
    "\u00ad",       # soft hyphen (Cf)
    "\u115f",       # Hangul choseong filler
    "\ufffc",       # object replacement character
    "\U000e006e",   # tag character (Cf)
    "\u0378",       # unassigned (Cn)
    "\ufdd0",       # noncharacter (Cn)
    "\U000323b1",   # unassigned astral (Cn)
]


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_evidence_negation_split_by_invisible_abstains(glyph):
    with pytest.raises(ValueError):
        verify_against_evidence(
            "В каноне 450 ответов.",
            f"В каноне н{glyph}е 450 ответов.")


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_answer_negation_split_by_invisible_abstains(glyph):
    with pytest.raises(ValueError):
        verify_against_evidence(
            f"В каноне н{glyph}е 450 ответов.", EVIDENCE)


def test_bound_and_scale_split_by_invisible_abstain():
    for answer in ("В каноне боль\u2800ше 450 ответов.",
                   "В каноне 450 ты\u2800сяч ответов.",
                   "В каноне д\u2800о 450 ответов."):
        with pytest.raises(ValueError):
            verify_against_evidence(answer, EVIDENCE)
    for evidence in ("В каноне боль\u2800ше 450 ответов.",
                     "В каноне 450 ты\u2800сяч ответов."):
        with pytest.raises(ValueError):
            verify_against_evidence("В каноне 450 ответов.", evidence)


def test_quote_attribution_negation_split_by_invisible_abstains():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "Он сказал «рост из малого», в каноне 450 ответов.",
            "Он н\u2800е сказал «рост из малого», в каноне 450 ответов.")


def test_visually_identical_invisible_text_still_confirms():
    # Stripping joins the seen word/number back together, both ways.
    verify_against_evidence("В каноне 4\u280050 ответов.", EVIDENCE)
    verify_against_evidence(
        "В каноне 450 ответов.", "В каноне 4\u280050 ответов.")
    verify_against_evidence(
        "Бер\u2800лин: в каноне 450 ответов.",
        "Берлин: в каноне 450 ответов.")
    with pytest.raises(ValueError):
        verify_against_evidence(
            "Бер\u2800лин: в каноне 450 ответов.",
            "Гамбург: в каноне 450 ответов.")


def test_snippet_carries_no_invisible():
    _status, snippets, _none = verify_against_evidence(
        "В каноне 450 ответов.", "В каноне 450\u2800 ответов.")
    assert "\u2800" not in snippets[0]


@pytest.mark.parametrize("claim,answer", [
    ("½", "В каноне доля ½ и 450 ответов."),
    ("10²", "В каноне степень 10² и 450 ответов."),
    ("Ⅻ", "В каноне глава Ⅻ и 450 ответов."),
    ("H₂O", "Формула H₂O, в каноне 450 ответов."),
    ("①", "В каноне пункт ① и 450 ответов."),
])
def test_numeric_glyph_cannot_ride_on_true_number(claim, answer):
    assert claim in extract_claims(answer)
    with pytest.raises(ValueError):
        verify_against_evidence(answer, EVIDENCE)


@pytest.mark.parametrize("answer", [
    "В каноне доля ½ и 450 ответов.",
    "В каноне степень 10² и 450 ответов.",
    "В каноне глава Ⅻ и 450 ответов.",
    "Формула H₂O, в каноне 450 ответов.",
])
def test_numeric_glyph_confirms_on_verbatim_evidence(answer):
    verify_against_evidence(answer, answer)


def test_numeric_glyph_wrong_value_abstains():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "В каноне степень 10² и 450 ответов.",
            "В каноне степень 20² и 450 ответов.")
