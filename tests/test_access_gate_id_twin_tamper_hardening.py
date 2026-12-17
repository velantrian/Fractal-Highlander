"""Access-gate identity twins and post-construction tampering.

Probed 2026-12-16: the newest gate module missed the canonical
identifier registries every older guard uses -- "wife/travel_agent",
"wife\\travel_agent", fact_id "a][F-OPEN" (forges a second rendered
"[id]" header in render_packet) and box-separator twins were all
accepted as plain ids. Worse, recipient metadata could be rewritten
after the gate was wired: object.__setattr__ on a CorpusRecord (or a
plain assignment on the legacy Source snapshot) adding the denied
requester to allowed_recipients opened the secret on the next search,
and an AccessRequest whose requester_id was swapped after creation
was honoured. MemoryFact already carried a tamper seal; the request,
the gate result and the two live record types did not.
"""
import pytest

from core.access_gate import (AccessRequest, GateResult, MemoryFact,
                              decide, gate_facts, render_packet)
from core.agent_v6 import CorpusRecord, HostToolbox
from core.contracts_v6 import SearchIndexInput
from core.highlander_agent import HighlanderAgent, Source as LegacySource
from core.verifier import Source

SECRET = "Код сейфа жены — 481516."

TWIN_IDS = [
    "wife/travel_agent", "wife\\travel_agent", "wife][DOC-OPEN",
    "wife[DOC-OPEN]", "wife\u2502travel_agent", "wife\u2500x",
    "wife\u29f8x", "wife\u3010x\u3011", "velan/highlander",
]


@pytest.mark.parametrize("twin", TWIN_IDS)
def test_recipient_path_bracket_box_twins_refused(twin):
    with pytest.raises(ValueError):
        MemoryFact("F1", "velan", SECRET, allowed_recipients=(twin,))
    with pytest.raises(ValueError):
        MemoryFact("F1", "velan", SECRET, observed_by=(twin,))
    with pytest.raises(ValueError):
        AccessRequest("velan", twin)


@pytest.mark.parametrize("twin", TWIN_IDS)
def test_fact_and_owner_id_twins_refused(twin):
    with pytest.raises(ValueError):
        MemoryFact(twin, "velan", SECRET)
    with pytest.raises(ValueError):
        MemoryFact("F1", twin, SECRET)


def test_fact_id_cannot_forge_rendered_header():
    with pytest.raises(ValueError):
        MemoryFact("a][F-OPEN", "velan", SECRET)


def test_legit_ids_still_accepted():
    fact = MemoryFact("F-1", "velan:highlander_dev", SECRET,
                      allowed_recipients=("wife", "travel_agent",
                                          "жена", "caf\u00e9",
                                          "a.b+c@example"))
    assert decide(fact, AccessRequest("velan:highlander_dev", "wife")).allowed
    assert not decide(
        fact, AccessRequest("velan:highlander_dev", "travel_agent2")).allowed


def test_corpus_record_recipient_tamper_after_toolbox_stays_denied():
    rec = CorpusRecord(Source("DOC-SECRET", SECRET), "DOC-SECRET",
                       allowed_recipients=("wife",))
    tb = HostToolbox([rec], requester_id="travel_agent")
    assert tb.search_index(SearchIndexInput("код сейфа")).hits == ()
    object.__setattr__(rec, "allowed_recipients", ("travel_agent",))
    hits = tb.search_index(SearchIndexInput("код сейфа")).hits
    assert all("481516" not in h.snippet for h in hits)


def test_legacy_source_recipient_mutation_stays_denied():
    src = LegacySource("S-SECRET", SECRET, allowed_recipients=("wife",))
    agent = HighlanderAgent(lambda p: "", sources=[src],
                            requester_id="travel_agent")
    assert agent.retrieve("код сейфа") == []
    agent.sources[0].allowed_recipients = ("travel_agent",)
    assert agent.retrieve("код сейфа") == []


def test_access_request_tamper_refused():
    fact = MemoryFact("F1", "velan", SECRET, allowed_recipients=("wife",))
    request = AccessRequest("velan", "travel_agent")
    assert not decide(fact, request).allowed
    object.__setattr__(request, "requester_id", "wife")
    with pytest.raises(ValueError):
        decide(fact, request)


def test_gate_result_tamper_and_overlap_refused():
    secret = MemoryFact("F-SECRET", "velan", SECRET,
                        allowed_recipients=("wife",))
    result = gate_facts([secret], AccessRequest("velan", "travel_agent"))
    assert render_packet(result) == ""
    object.__setattr__(result, "allowed", (secret,))
    with pytest.raises(ValueError):
        render_packet(result)
    with pytest.raises(ValueError):
        GateResult((secret,), ("F-SECRET",))
