"""Cache key retention / eviction (2026-12-16): stem and scan caches
keyed by the full text retained mutated-away texts forever (60
few-stem records = 18M key chars, scan cache 76.8M) and, with no
eviction, a legit text could never cache again once junk filled
the stem cache.  Keys are now SHA-256 digests and all three caches
(stem, scan, gate) are LRU-bounded."""
from core.agent_v6 import CorpusRecord, HostToolbox, _cache_key
from core.contracts_v6 import SearchIndexInput
from core.verifier import Source


def _tb(text="alpha beta."):
    return HostToolbox([CorpusRecord(Source("A", text), "A")])


def test_cache_keys_are_digests_not_texts():
    tb = _tb(("alpha " * 50000) + "unique.")
    assert tb.search_index(SearchIndexInput("alpha")).hits
    assert tb._stem_cache
    assert all(type(k) is bytes and len(k) == 32
               for k in tb._stem_cache)
    tb._tainted(tb.records[0])
    assert all(type(k) is bytes and len(k) == 32
               for k in tb._scan_cache)


def test_cache_key_boundary_unambiguous():
    assert _cache_key("ab", "c") != _cache_key("a", "bc")
    assert _cache_key("alpha") == _cache_key("alpha")
    assert _cache_key("alpha") != _cache_key("alpha ")


def test_mutated_junk_evicted_legit_caches_again():
    tb = _tb()
    for i in range(2100):
        object.__setattr__(tb.records[0].source, "text",
                           f"junk{i} alpha.")
        tb.search_index(SearchIndexInput("alpha"))
    assert len(tb._stem_cache) <= 2 * 999
    object.__setattr__(tb.records[0].source, "text",
                       "legitfinal alpha.")
    assert tb.search_index(SearchIndexInput("legitfinal")).hits
    assert _cache_key("legitfinal alpha.", "A") in tb._stem_cache


def test_rewritten_text_still_not_stale():
    tb = _tb("budget memory graph.")
    assert tb.search_index(SearchIndexInput("budget")).hits
    object.__setattr__(tb.records[0].source, "text",
                       "quantum teleport only.")
    assert tb.search_index(SearchIndexInput("quantum")).hits
    assert not tb.search_index(SearchIndexInput("budget")).hits


def test_scan_cache_lru_bounded_and_fresh():
    recs = [CorpusRecord(Source(f"S{i}", f"alpha fact {i}."),
                         f"S{i}") for i in range(300)]
    tb = HostToolbox(recs)
    for r in recs:
        assert tb._tainted(r) is False
    assert len(tb._scan_cache) <= 256
    assert tb._tainted(recs[0]) is False  # evicted: rescan, honest

