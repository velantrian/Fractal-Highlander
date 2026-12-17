"""Outer-cancel propagation + graphrag central-tokeniser parity.

2026-12-16 curator cycle verification: app.py health/diagnostics and
main.py cmd_clear were already moved to bounded_await by a parallel
cycle (test_app_main_raw_driver_hardening covers hang/forge/driver
TimeoutError/self-cancel at a 0.2s budget), and graphrag_policy was
already migrated from its local mark-token regex to the central
word_token_spans (boundary_chars). What was not pinned:

1. Outer cancellation must propagate as CancelledError from all three
   driver sites -- never converted to a clean RuntimeError/503/502
   attestation, and a cancelled clear must not build indices.
2. Tokenisation parity: against the former fixed-range mark-token
   pattern (letters + U+0300-036F/1AB0-1AFF/1DC0-1DFF/20D0-20FF/
   FE20-FE2F continuation, digits excluded, clause boundaries kept),
   the central word_tokens diverges only by keeping mark-script words
   whole (Indic/Thai/Hebrew/Arabic marks outside the fixed ranges) --
   every divergence is a merge of fragments, never a new split of a
   token the old pattern kept whole. Measured 2026-12-16 on 23
   strings: 13 identical, 10 differing, all 10 fixing.
"""
import asyncio
import re
from types import SimpleNamespace

import pytest

import app
import main as cli
from core.text_utils import word_tokens

_OLD_MARK_TOKEN_RE = re.compile(
    r"[^\W\d_](?:[^\W\d_]|"
    r"[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff"
    r"\ufe20-\ufe2f])*|[,.;:!?…]")
_BOUNDARY = ",.;:!?…"


def _hanging_graphiti():
    async def execute_query(cypher, **params):
        await asyncio.sleep(30)

    g = SimpleNamespace(
        driver=SimpleNamespace(execute_query=execute_query), built=False)

    async def build():
        g.built = True

    g.build_indices_and_constraints = build
    return g


@pytest.mark.parametrize("site", ["health", "diagnostics", "clear"])
def test_outer_cancel_propagates_never_attested(monkeypatch, site):
    g = _hanging_graphiti()

    async def dep():
        return g

    monkeypatch.setattr(app, "get_graphiti_dep", dep)
    monkeypatch.setattr(cli, "ensure_graphiti", dep)

    async def mig(_g):
        return {}

    monkeypatch.setattr(cli, "apply_migrations", mig)

    async def run():
        if site == "health":
            coro = app.health_check()
        elif site == "diagnostics":
            coro = app.diagnose_memory_conflicts("Real")
        else:
            coro = cli.cmd_clear(
                SimpleNamespace(confirm="CLEAR_ALL_MEMORY"))
        task = asyncio.create_task(coro)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    asyncio.run(run())
    assert g.built is False


_CASES = [
    "cafe\u0301 ni\u0301cht phra\u0301se",
    "сло\u0301вом не\u0301 нужно",
    "भाषा समूह विषय",
    "বাংলা ঢাকা",
    "தமிழ் வணக்கம்",
    "กินข้าว",
    "北京 主题",
    "Київ Україна",
    "naïve façade",
    "a\u20d0b c\ufe20d e\u1dc0f",
    "x\u0488y z\u0654w",
    "word\u093c word\u09cd",
    "e\u034f f\u0610 g\u064b",
    "не знаю, покажи 123 темы; भाषा! 北京?",
    "don't overall themes",
    "a_b c-d e.f",
    "\u0301leading mark",
    "trailing\u0301",
    "한국어 조선말",
    "ελληνικά α\u0301λφα",
    "עברית שָׁלוֹם",
    "العربية مرحبا",
    "हिन्दी मराठी ਪੰਜਾਬੀ ಕನ್ನಡ മലയാളം සිංහල",
]


@pytest.mark.parametrize("text", _CASES)
def test_central_tokens_never_split_what_old_pattern_kept(text):
    old = _OLD_MARK_TOKEN_RE.findall(text)
    new = word_tokens(text, include_digits=False,
                      boundary_chars=_BOUNDARY)
    if old == new:
        return
    # Fixing divergence only: fewer-or-equal tokens, and removing all
    # combining marks from both sequences yields the same letter
    # stream -- the central tokeniser merges fragments the fixed
    # ranges shattered, it never drops or invents letters.
    assert len(new) <= len(old)

    import unicodedata

    def strip(tokens):
        return "".join(
            ch for tok in tokens for ch in tok
            if ch not in _BOUNDARY
            and unicodedata.category(ch) not in ("Mn", "Mc", "Me"))

    assert strip(new) == strip(old)


def test_central_tokens_keep_mark_script_words_whole():
    assert word_tokens("भाषा समूह", include_digits=False) == [
        "भाषा", "समूह"]
    assert word_tokens("กินข้าว", include_digits=False) == ["กินข้าว"]
    assert word_tokens(
        "не знаю, покажи 123 темы; भाषा!",
        include_digits=False, boundary_chars=_BOUNDARY) == [
        "не", "знаю", ",", "покажи", "темы", ";", "भाषा", "!"]
