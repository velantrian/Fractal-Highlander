"""Egyptian blanks / null notehead / filler modifiers must not hide meaning.

U+13441/U+13442 (Lo full/half blank), U+1D159 (So null notehead),
U+16FE4 (Mn Khitan filler) and U+13440/U+13447-U+13455 (Mn Egyptian
mirror/damaged modifiers) render as blank or nothing. The centre
(core.text_utils) and prompt_boundary already treat them so, but the
cue-matching modules kept local invisible sets without them (probed
2026-12-16): "del<blank>ete" and even "delete<blank>" routed FAST
unchecked, evidence "n<blank>ot 450 answers" CONFIRMED the positive
claim, and tier-1 extract_critical dropped the negation while keeping
the modality. Stripping happens only in checked copies; stored and
answered text stays verbatim. Egyptian lost signs U+13443-U+13446 and
the real notehead U+1D158 are visible and stay legal.
"""
import pytest

from core.adaptive_answer import AnswerStatus, Route, classify
from core.agent_v6 import _plain_label, _redact
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.highlander_agent import _strip_invisible as agent_strip
from core.verifier import HighlanderVerifier, Source, extract_critical
from tests.support.egyptian import LOST_SIGN, LOST_SIGN_CORNER

GLYPHS = ["\U00013441", "\U00013442", "\U0001d159", "\U00016fe4",
          "\U00013440", "\U00013447", "\U00013455"]
ANSWER = "450 answers in canon"


@pytest.mark.parametrize("glyph", GLYPHS)
def test_blank_glyph_negation_abstains(glyph):
    evidence = f"n{glyph}ot {ANSWER}"
    with pytest.raises(ValueError):
        verify_against_evidence(ANSWER, evidence)
    assert verify_with_derivation(ANSWER, evidence).status \
        is not AnswerStatus.CONFIRMED


@pytest.mark.parametrize("glyph", GLYPHS)
def test_blank_glyph_honest_evidence_still_confirms(glyph):
    status, _snippets, _ = verify_against_evidence(
        ANSWER, f"{ANSWER}{glyph}")
    assert status is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("glyph", GLYPHS)
@pytest.mark.parametrize("query", [
    "del{glyph}ete the file",
    "delete{glyph}",
    "уда{glyph}ли память",
    "pa{glyph}y the invoice now",
    "pass{glyph}word please",
])
def test_blank_glyph_risk_cue_routes_deep(glyph, query):
    assert classify(query.format(glyph=glyph)).route is Route.DEEP_FIRST


@pytest.mark.parametrize("glyph", GLYPHS)
def test_blank_glyph_tier1_fails_closed(glyph):
    tokens = extract_critical(f"The meeting is n{glyph}ot planned")
    assert tokens.negations == frozenset()
    assert tokens.modalities == frozenset()


@pytest.mark.parametrize("glyph", GLYPHS)
def test_blank_glyph_source_id_twin_not_eligible(glyph):
    verifier = HighlanderVerifier(owner_scope="velan")
    twin = Source(source_id=f"src{glyph}1", text="450 answers",
                  owner_scope="velan")
    assert verifier.is_eligible(twin) is False
    with pytest.raises(ValueError):
        HighlanderVerifier(owner_scope=f"velan{glyph}")


@pytest.mark.parametrize("glyph", GLYPHS)
def test_blank_glyph_denial_cue_joined(glyph):
    assert agent_strip(f"false{glyph} that") == "false that"


@pytest.mark.parametrize("glyph", GLYPHS)
def test_blank_glyph_agent_v6_label_and_redact(glyph):
    with pytest.raises(ValueError):
        _plain_label(f"velan{glyph}", "owner")
    assert glyph not in _redact(f"token sk-{glyph}abc123456789")


def test_visible_egyptian_and_notehead_stay_legal():
    # Lost signs and the real notehead are seen text, not blanks.
    for glyph in (LOST_SIGN, LOST_SIGN_CORNER, "\U0001d158"):
        assert agent_strip(f"a{glyph}b") == f"a{glyph}b"
        status, _snippets, _ = verify_against_evidence(
            ANSWER, f"{ANSWER} {glyph}")
        assert status is AnswerStatus.CONFIRMED


def test_digit_four_is_not_an_invisible_glyph():
    # Regression 2026-12-16: the short escape for U+16FE4 parses as
    # U+16FE + literal "4", so the digit 4 itself was invisible and every source mentioning 4 (or a
    # date with 4) lost eligibility. The filler is U+16FE4.
    verifier = HighlanderVerifier()
    src = Source("S4", "The budget is 450 euros in Hamburg.")
    assert verifier.is_eligible(src) is True
    assert extract_critical("450 answers").numbers == frozenset({"450"})


def test_khitan_filler_is_astral_not_bmp_table():
    # U+16FE4 in the BMP table made _bmp_ranges emit a character class
    # containing literal "4": the hint fired on every text with a 4 and
    # the filler alone (no digit) never fired it. It belongs with the
    # astral blanks.
    from core.answer_verifier import _INVISIBLE_HINT, _strip_invisible
    assert _strip_invisible("n\U00016fe4ot") == "not"
    assert _strip_invisible("40 euros") == "40 euros"
    assert not _INVISIBLE_HINT.search("450 answers")
