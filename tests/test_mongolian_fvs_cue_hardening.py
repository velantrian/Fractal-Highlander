"""Mongolian free variation selectors must not hide meaning.

U+180B-U+180D/U+180F are assigned Mn default-ignorable glyphs. The
shared centre (core.text_utils) already strips/refuses them, but the
cue-matching modules kept their own invisible sets without them
(probed 2026-12-16): evidence "n<FVS>ot 450 answers" confirmed the
positive claim through both verifiers, "del<FVS>ete" / "pass<FVS>word"
routed FAST unchecked, tier-1 extract_critical lost the negation, a
Source id twin "src<FVS>1" was accepted, the Highlander denial cue
"false<FVS> that" stayed split, and agent_v6 labels/redaction let the
glyph through. Stripping happens only in checked copies; stored and
answered text stays verbatim, and visible combining marks (accents,
Devanagari vowel signs) stay legal.
"""
import pytest

from core.adaptive_answer import AnswerStatus, Route, classify
from core.agent_v6 import _plain_label, _redact
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.highlander_agent import _strip_invisible as agent_strip
from core.verifier import HighlanderVerifier, Source, extract_critical

FVS = ["\u180b", "\u180c", "\u180d", "\u180f"]
ANSWER = "450 answers in canon"


@pytest.mark.parametrize("fvs", FVS)
def test_fvs_negation_abstains(fvs):
    evidence = f"n{fvs}ot {ANSWER}"
    with pytest.raises(ValueError):
        verify_against_evidence(ANSWER, evidence)
    assert verify_with_derivation(ANSWER, evidence).status \
        is not AnswerStatus.CONFIRMED


@pytest.mark.parametrize("fvs", FVS)
def test_fvs_honest_evidence_still_confirms(fvs):
    # The glyph is invisible, so the seen text is the honest text.
    status, _snippets, _ = verify_against_evidence(
        ANSWER, f"{ANSWER}{fvs}")
    assert status is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("fvs", FVS)
@pytest.mark.parametrize("query", [
    "del{fvs}ete the file",
    "уда{fvs}ли память",
    "pa{fvs}y the invoice now",
    "pass{fvs}word please",
])
def test_fvs_risk_cue_routes_deep(fvs, query):
    assert classify(query.format(fvs=fvs)).route is Route.DEEP_FIRST


@pytest.mark.parametrize("fvs", FVS)
def test_fvs_tier1_fails_closed(fvs):
    # Tier-1 contract: invisible-bearing text is refused whole, never
    # read with the negation dropped and the modality kept.
    tokens = extract_critical(f"The meeting is n{fvs}ot planned")
    assert tokens.negations == frozenset()
    assert tokens.modalities == frozenset()


@pytest.mark.parametrize("fvs", FVS)
def test_fvs_source_id_twin_not_eligible(fvs):
    verifier = HighlanderVerifier(owner_scope="velan")
    twin = Source(source_id=f"src{fvs}1", text="450 answers",
                  owner_scope="velan")
    assert verifier.is_eligible(twin) is False
    with pytest.raises(ValueError):
        HighlanderVerifier(owner_scope=f"velan{fvs}")


@pytest.mark.parametrize("fvs", FVS)
def test_fvs_denial_cue_joined(fvs):
    assert agent_strip(f"false{fvs} that") == "false that"


@pytest.mark.parametrize("fvs", FVS)
def test_fvs_agent_v6_label_and_redact(fvs):
    with pytest.raises(ValueError):
        _plain_label(f"velan{fvs}", "owner")
    assert fvs not in _redact(f"token sk-{fvs}abc123456789")


def test_visible_combining_marks_stay_legal():
    # Accents and visible Mc vowel signs are seen text, not invisibles.
    assert classify("расскажи про кафе\u0301").route is Route.FAST
    assert agent_strip("का") == "का"
    status, _snippets, _ = verify_against_evidence(
        ANSWER, f"{ANSWER} cafe\u0301")
    assert status is AnswerStatus.CONFIRMED
