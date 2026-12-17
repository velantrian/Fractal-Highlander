"""search_index stem cache (2026-12-16): repeated searches over the
same fixed corpus must not rescan every record's full text, and the
cache must never serve stale stems for a rewritten record."""
import core.agent_v6 as agent_v6
from core.agent_v6 import CorpusRecord, HostToolbox
from core.contracts_v6 import SearchIndexInput
from core.verifier import Source


def _tb():
    return HostToolbox([
        CorpusRecord(Source("DOC-1", "Бюджет памяти и граф provenance."), "DOC-1"),
        CorpusRecord(Source("DOC-2", "Телепорт на Марс не подтверждён."), "DOC-2"),
    ])


def test_repeat_search_reuses_stems(monkeypatch):
    tb = _tb()
    first = tb.search_index(SearchIndexInput("бюджет памяти"))
    calls = []
    real = agent_v6._stems
    monkeypatch.setattr(agent_v6, "_stems",
                        lambda t: (calls.append(t), real(t))[1])
    second = tb.search_index(SearchIndexInput("бюджет памяти"))
    assert [h.src_id for h in second.hits] == [h.src_id for h in first.hits]
    # Only the query itself is stemmed again; record texts are cached.
    assert calls == ["бюджет памяти"]


def test_rewritten_text_is_rescanned_not_stale():
    tb = _tb()
    assert tb.search_index(SearchIndexInput("бюджет")).hits
    object.__setattr__(tb.records[0].source, "text",
                       "Совсем другой текст про квантовый телепорт.")
    assert tb.search_index(SearchIndexInput("квантовый телепорт")).hits
    hits = tb.search_index(SearchIndexInput("бюджет")).hits
    assert all("Бюджет" not in h.snippet for h in hits)


def test_rewritten_doc_id_is_rescanned():
    tb = _tb()
    tb.search_index(SearchIndexInput("бюджет"))
    object.__setattr__(tb.records[0], "doc_id", "zebraunique")
    assert tb.search_index(SearchIndexInput("zebraunique")).hits


def test_huge_unique_word_record_not_retained():
    text = " ".join(f"{i:05d}x" for i in range(9000))
    tb = HostToolbox([CorpusRecord(Source("BIG", text), "BIG")])
    assert tb.search_index(SearchIndexInput("00001x")).hits
    assert tb._stem_cache == {}
    # Still correct on a repeat search (plain rescan path).
    assert tb.search_index(SearchIndexInput("08999x")).hits
