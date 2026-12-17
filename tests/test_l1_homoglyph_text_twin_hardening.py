"""L1 consolidation: homoglyph/compat text twins crowd recent context.

Probed 2026-12-16: episode-id dedupe folds Cyrillic/Greek confusables,
but the identical-text collapse digested only casefolded text, so
"fact about memory" beside "fаct about memory" (Cyrillic а) rendered
as two recent facts, and fullwidth / small-capital spellings did the
same. The fold is majority-script aware: a Latin letter smuggled into
a Russian word folds back to Cyrillic, while honest pure-script words
that merely share glyph shapes ("рот" vs "pot") stay distinct facts.
"""

from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1


def _ep(uuid, content):
    now = datetime.now(timezone.utc)
    return {"uuid": uuid, "content": content, "created_at": now.isoformat()}


def _install(monkeypatch, episodes):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            return NS(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "honest,twin",
    [
        ("fact about memory", "f\u0430ct about memory"),      # Cyrillic а
        ("memory note", "mem\u03bfry note"),                  # Greek omicron
        ("not ready", "\u0578ot ready"),                      # Armenian ո
        ("fact about memory", "\uff46\uff41\uff43\uff54 about memory"),
        ("velan memory", "\u1d65\u1d07\u029f\u1d00\u0274 memory"),
        ("память жива", "пaмять жива"),                       # Latin a
        ("ομάδα έτοιμη", "oμάδα έτοιμη"),                     # Latin o
    ],
)
async def test_l1_homoglyph_text_twin_collapses(monkeypatch, honest, twin):
    _install(monkeypatch, [_ep("a", honest), _ep("b", twin)])
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("•") == 1
    assert honest in out


@pytest.mark.asyncio
async def test_l1_homoglyph_text_twin_collapses_without_ids(monkeypatch):
    _install(
        monkeypatch,
        [_ep(None, "fact about memory"), _ep(None, "f\u0430ct about memory")],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("•") == 1


@pytest.mark.asyncio
async def test_l1_pure_script_lookalike_words_stay_distinct(monkeypatch):
    # Honest bilingual facts whose glyphs happen to share shapes are
    # two facts, not a forged twin: no script mixing inside a word.
    _install(
        monkeypatch,
        [_ep("a", "рот"), _ep("b", "pot"), _ep("c", "память"),
         _ep("d", "memory")],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("•") == 4
    for word in ("рот", "pot", "память", "memory"):
        assert word in out
