"""contracts_v6 Mc-virama/Me twins + currency phantoms.

Foundation is memory/provenance/verifier/Observer/permission boundaries;
databases are interchangeable tools. Neo4j not required (Velan 2026-12-15).
Local only: no Nemotron/DeepSeek calls.
"""
import pytest

from core.contracts_v6 import (
    AtomicClaim, ContradictionEntry, ObserverLedger, OpaqueIdMap,
    SearchIndexInput, SentenceSpan, SubmitVerdictInput,
)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
ME = "\u20dd"


@pytest.mark.parametrize("v", VIRAMAS + [ME])
def test_opaque_twin_real_id_refused_not_second_src(v):
    m = OpaqueIdMap()
    assert m.register("doc-1") == "SRC-001"
    with pytest.raises(ValueError):
        m.register("doc-1" + v)


@pytest.mark.parametrize("bad", ["$", "€", "£", "$€"])
def test_opaque_currency_phantom_refused(bad):
    with pytest.raises(ValueError):
        OpaqueIdMap().register(bad)


@pytest.mark.parametrize("v", VIRAMAS + [ME])
def test_claim_answer_query_twin_refused(v):
    with pytest.raises(ValueError):
        AtomicClaim("fact" + v, "NOT_FOUND", ())
    with pytest.raises(ValueError):
        SubmitVerdictInput("UNKNOWN", "answer" + v, ())
    with pytest.raises(ValueError):
        SearchIndexInput("mem" + v + "ory")


@pytest.mark.parametrize("bad", ["$", "€", "£"])
def test_claim_answer_query_goal_currency_phantom_refused(bad):
    with pytest.raises(ValueError):
        AtomicClaim(bad, "NOT_FOUND", ())
    with pytest.raises(ValueError):
        SubmitVerdictInput("UNKNOWN", bad, ())
    with pytest.raises(ValueError):
        SearchIndexInput(bad)
    with pytest.raises(ValueError):
        ObserverLedger("t1", bad, "personal", "SHORT")


@pytest.mark.parametrize("v", VIRAMAS + [ME])
def test_ledger_scope_and_conflict_key_twin_refused(v):
    with pytest.raises(ValueError):
        ObserverLedger("t1", "goal", "personal" + v, "SHORT")
    with pytest.raises(ValueError):
        ContradictionEntry("k" + v, "SRC-001", "2026-01-01", "",
                           "SRC-002", "2026-01-02", "")


@pytest.mark.parametrize("bad", VIRAMAS + ["...", "$", "€", ME, "\u2800"])
def test_sentence_phantom_refused(bad):
    with pytest.raises(ValueError):
        SentenceSpan("SRC-001:S1", 1, bad)


def test_honest_forms_kept():
    m = OpaqueIdMap()
    assert m.register("doc-1") == "SRC-001"
    assert m.register("$100-doc") == "SRC-002"
    AtomicClaim("café Велан $100 ☀ का", "NOT_FOUND", ())
    SearchIndexInput("память Велан")
    SubmitVerdictInput("UNKNOWN", "Не знаю ❤", ())
    SentenceSpan("SRC-001:S1", 1, "Цена $100.")
    SentenceSpan("SRC-001:S1", 1, "का fact.")
    ObserverLedger("t1", "цель", "personal", "SHORT")
