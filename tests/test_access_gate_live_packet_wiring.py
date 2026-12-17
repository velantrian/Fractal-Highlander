"""Recipient gate on the live agent packet path (MemArena wiring).

A denied fact must not reach the model packet at all: not its text,
not its real id/doc_id, not via search, read_span, calc/verdict refs,
related/supersedes metadata, or an Oracle hand-fed packet render.
"""
import json

import pytest

from core.access_gate import AccessRequest, MemoryFact
from core.agent_v6 import AgentV6, CorpusRecord, HostToolbox, render_packet_prompt
from core.contracts_v6 import ReadSpanInput, SearchIndexInput
from core.highlander_agent import HighlanderAgent, Source as LegacySource
from core.verifier import Source

SECRET = "Код сейфа жены — 481516."
OPEN = "Бюджет поездки жены — 900 евро."


def recs():
    return [
        CorpusRecord(Source("DOC-SECRET", SECRET), "DOC-SECRET",
                     allowed_recipients=("wife",)),
        CorpusRecord(Source("DOC-OPEN", OPEN), "DOC-OPEN",
                     allowed_recipients=("wife", "travel_agent")),
        CorpusRecord(Source("DOC-PRIVATE", "Личный дневник владельца."),
                     "DOC-PRIVATE"),
    ]


def test_search_and_read_span_gate_denied_recipient():
    tb = HostToolbox(recs(), requester_id="travel_agent")
    hits = tb.search_index(SearchIndexInput("сейфа жены бюджет поездки дневник", limit=10)).hits
    blob = json.dumps([h.__dict__ for h in hits], ensure_ascii=False, default=str)
    assert "481516" not in blob and "DOC-SECRET" not in blob
    assert "дневник" not in blob  # no recipients listed -> owner only
    assert any("900" in h.snippet for h in hits)  # allowed fact present
    # Oracle: guessing the opaque id still reads nothing.
    for oid in ("SRC-001", "SRC-002", "SRC-003"):
        out = tb.read_span(ReadSpanInput(oid))
        text = " ".join(s.text for s in out.sentences)
        assert "481516" not in text and "дневник" not in text


def test_allowed_recipient_and_owner_see_fact():
    for requester in ("wife", None):  # None = owner asking own agent
        tb = HostToolbox(recs(), requester_id=requester)
        hits = tb.search_index(SearchIndexInput("код сейфа жены")).hits
        assert any("481516" in h.snippet for h in hits)


def test_live_agent_packet_never_contains_denied_fact():
    packets = []

    def model(packet):
        packets.append(json.dumps(packet, ensure_ascii=False, default=str))
        return {"tool_calls": [{"name": "submit_verdict", "args": {
            "verdict": "UNKNOWN", "answer": "Не знаю.",
            "claims": [{"claim": "Не найдено.", "provenance": "NOT_FOUND",
                        "evidence_refs": []}]}}]}

    AgentV6(recs(), model, requester_id="travel_agent").run(
        "Какой код сейфа жены и бюджет поездки?")
    assert packets
    assert all("481516" not in p and "DOC-SECRET" not in p for p in packets)
    assert any("900" in p for p in packets)  # host prefetch allowed fact


def test_render_packet_prompt_gates_oracle_facts():
    facts = [
        MemoryFact("F-SECRET", "velan:highlander_dev", SECRET,
                   allowed_recipients=("wife",)),
        MemoryFact("F-OPEN", "velan:highlander_dev", OPEN,
                   allowed_recipients=("wife", "travel_agent")),
    ]
    rendered = render_packet_prompt(
        {"observations": []},
        access_request=AccessRequest("velan:highlander_dev", "travel_agent"),
        facts=facts)
    assert "481516" not in rendered and "F-SECRET" not in rendered
    assert "900" in rendered


def test_forged_recipient_id_refused():
    for forged in ("wife\u2800", "wif\u0435", " wife", "wife "):
        with pytest.raises(ValueError):
            HostToolbox(recs(), requester_id=forged)
        with pytest.raises(ValueError):
            AgentV6(recs(), lambda p: {}, requester_id=forged)


def test_ego_unobserved_fact_hidden_even_from_owner():
    records = [CorpusRecord(
        Source("DOC-EGO", "Разговор без владельца про сейф 481516."),
        "DOC-EGO", allowed_recipients=("wife",), observed_by=("wife",))]
    tb = HostToolbox(records)  # owner
    assert tb.search_index(SearchIndexInput("сейф 481516")).hits == ()


def test_legacy_agent_retrieve_and_packet_gate():
    sources = [
        LegacySource("S-SECRET", SECRET, allowed_recipients=("wife",)),
        LegacySource("S-OPEN", OPEN, allowed_recipients=("wife", "travel_agent")),
    ]
    agent = HighlanderAgent(lambda p: "", sources=sources,
                            requester_id="travel_agent")
    picked = agent.retrieve("код сейфа жены бюджет поездки")
    assert [s.source_id for s in picked] == ["S-OPEN"]
    # Oracle: hand the denied source straight to the packet renderer.
    packet = agent._packet("код сейфа?", "answer", sources)
    assert "481516" not in packet and "900" in packet


def test_legacy_default_owner_unchanged():
    sources = [LegacySource("S-1", "Бюджет Gemini не более одного доллара.")]
    agent = HighlanderAgent(lambda p: "", sources=sources)
    assert [s.source_id for s in agent.retrieve("бюджет Gemini")] == ["S-1"]
