"""contracts_v6 Egyptian-blank hardening (2026-12-16).

Egyptian full/half blank (U+13441/U+13442, Lo), musical null notehead
(U+1D159, So), Khitan filler (U+16FE4, Mn), Egyptian mirror/modifiers
(U+13440, U+13447-U+13455, Mn) render as nothing, yet contracts_v6's
local _BLANK_GLYPHS missed them while agent_v6/verifier already refuse
them: "velan"+blank minted a twin owner partition, a blank alone passed
as a query and as a citable sentence, "doc-1"+blank minted a second
opaque SRC id for the same real source, and a "default"+blank schema
key smuggled past the strip-key twin check. Lost signs
(U+13443-U+13446) stay visible and legal.
"""
import pytest

from core.contracts_v6 import (
    AtomicClaim, ContradictionEntry, ObserverLedger, OpaqueIdMap,
    RepairFeedback, SearchIndexInput, SentenceSpan, adapt_schema_for_provider,
)
from tests.support.egyptian import LOST_SIGN

BLANKS = [chr(o) for o in
          (0x13440, 0x13441, 0x13442, 0x1D159, 0x16FE4,
           *range(0x13447, 0x13456))]
LO_SO_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]


@pytest.mark.parametrize("blank", BLANKS)
def test_query_twin_refused(blank):
    with pytest.raises(ValueError):
        SearchIndexInput("velan" + blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_owner_scope_twin_refused(blank):
    with pytest.raises(ValueError):
        ObserverLedger("t1", "goal", "velan" + blank, "SHORT")


@pytest.mark.parametrize("blank", BLANKS)
def test_real_source_id_twin_refused(blank):
    with pytest.raises(ValueError):
        OpaqueIdMap().register("doc-1" + blank)


@pytest.mark.parametrize("blank", LO_SO_BLANKS)
def test_blank_only_query_refused(blank):
    with pytest.raises(ValueError):
        SearchIndexInput(blank)


@pytest.mark.parametrize("blank", LO_SO_BLANKS)
def test_blank_only_sentence_refused(blank):
    with pytest.raises(ValueError):
        SentenceSpan("SRC-001:S1", 1, blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_claim_and_conflict_key_twins_refused(blank):
    with pytest.raises(ValueError):
        AtomicClaim("Велан в Гамбурге" + blank, "INFERRED", ())
    with pytest.raises(ValueError):
        ContradictionEntry("place" + blank, "SRC-001", "2026-12-16", "a",
                           "SRC-002", "2026-12-16", "b")


@pytest.mark.parametrize("blank", BLANKS)
def test_failed_field_twin_refused(blank):
    with pytest.raises(ValueError):
        RepairFeedback(1, 3, "ERR_EMPTY_INPUT", "answer" + blank, (),
                       "must not be empty", "EMIT_UNKNOWN", False,
                       "0123456789abcdef")


@pytest.mark.parametrize("blank", BLANKS)
def test_schema_strip_key_twin_refused(blank):
    with pytest.raises(ValueError):
        adapt_schema_for_provider({"default" + blank: 1})


def test_honest_controls_stay_legal():
    assert SearchIndexInput("velan memory").query == "velan memory"
    # Lost signs are visible hieroglyphs, not blanks.
    assert SearchIndexInput("velan" + LOST_SIGN).query.endswith(LOST_SIGN)
    assert AtomicClaim("Велан в Гамбурге", "INFERRED", ()).claim
    assert OpaqueIdMap().register("doc-1") == "SRC-001"
    assert adapt_schema_for_provider({"type": "object"}) == {"type": "object"}
