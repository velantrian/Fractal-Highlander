"""L1 multi-glyph skeleton twins + distinct-glyph flood guard.

Probed 2026-12-16 ~21:50 CET (Gemini curator task): multi-glyph
spellings (rn/m, cl/d, vv/w) folded nowhere in L1, so an
identifier-like twin ("adrnin-1" beside "admin-1", "passvvord2"
beside "password2") rendered as a second recent fact; and a 10k row
of 10k distinct glyphs made _inert classify every glyph in Python
(~5-11ms/row, ~0.9s per 100 repeated rows), _has_visible scan the
distinct set, and the mixed-script digest count per character.

Fix, bounded on purpose: multi-glyph folds ONLY in the L1 dedupe
skeleton (text digest + episode-id key) and ONLY in identifier-like
tokens (digit/"_"/"-"). Prose and pure-alpha spellings stay
distinct ("burn"/"bum", "clear"/"dear", "wave"/"vvave",
"admin"/"adrnin") -- folding them would merge honest facts, the
standing judgement in core.text_utils; no identity/access/erasure
key folds multi-glyph. Residual: honest identifier-like twins
("burn2"/"bum2") collapse to one L1 line, fail-closed in dedupe
only; widening/narrowing is Велан's judgement call.

Flood: BMP candidate/visible regex classes derived at import from
the same registries (bitmap scan, early exit only when no hostile
glyph can be present), supplementary glyphs classify per distinct
glyph through a bounded cache. Semantics bit-identical to the old
per-glyph oracle (checked over every codepoint in the probe).
"""
import time
import unicodedata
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
            return NS(episodes=episodes, failed_scopes=[], truncated=False)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")


# --- multi-glyph: identifier-like twins collapse in the digest ---

@pytest.mark.parametrize("honest,twin", [
    ("admin-1 access granted", "adrnin-1 access granted"),   # rn/m
    ("password2 rotated", "passvvord2 rotated"),             # vv/w
    ("clear2 cache flushed", "dear2 cache flushed"),         # cl/d
    ("user_admin online", "user_adrnin online"),             # rn/m, "_"
    ("wave-9 hello", "vvave-9 hello"),                       # vv/w, "-"
    ("ADMIN-1 access", "ADRNIN-1 access"),                   # casefold first
])
def test_identifier_like_multiglyph_twin_collapses(honest, twin):
    assert l1._text_digest(honest) == l1._text_digest(twin)


@pytest.mark.parametrize("a,b", [
    ("burn the logs", "bum the logs"),        # honest prose rn/m
    ("clear the cache", "dear the cache"),    # honest prose cl/d
    ("wave hello", "vvave hello"),            # honest prose vv/w
    ("admin access granted", "adrnin access granted"),  # pure-alpha
    ("password rotated", "passvvord rotated"),          # pure-alpha
    ("learn to code", "leam to code"),        # rn inside a word
    ("clock tower", "dock tower"),            # cl at word start
])
def test_prose_multiglyph_stays_distinct(a, b):
    # False-positive guard: folding prose would merge honest facts.
    assert l1._text_digest(a) != l1._text_digest(b)


def test_identifier_like_residual_is_pinned():
    # Documented residual, fail-closed in dedupe only: honest
    # identifier-like twins collapse. If Велан narrows the rule,
    # this pin is the one to flip.
    assert l1._text_digest("burn2 logs") == l1._text_digest("bum2 logs")


@pytest.mark.asyncio
async def test_episode_id_multiglyph_twin_is_one_episode(monkeypatch):
    _install(monkeypatch, [
        _ep("admin-1", "first version of the note"),
        _ep("adrnin-1", "second version of the note"),
    ])
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("•") == 1


@pytest.mark.asyncio
async def test_pure_alpha_episode_ids_stay_distinct(monkeypatch):
    _install(monkeypatch, [
        _ep("burn", "burn the logs today"),
        _ep("bum", "bum note for tomorrow"),
        _ep("clear", "clear the cache please"),
        _ep("dear", "dear diary entry here"),
    ])
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("•") == 4


# --- distinct-glyph flood: semantics unchanged, early exit ---

def _old_inert(text):
    out = []
    for ch in text:
        if (ch in l1._MC_VIRAMAS or ch in l1._FORMAT_MN
                or unicodedata.category(ch) == "Me"
                or "\ufe00" <= ch <= "\ufe0f"
                or "\U000e0100" <= ch <= "\U000e01ef"):
            continue
        out.append(" " if ch in l1._BLANK_GLYPHS
                   or unicodedata.category(ch) in l1._INVISIBLE else ch)
    return "".join(out)


def _old_visible(text):
    return any(ch not in l1._BLANK_GLYPHS and ch not in l1._FORMAT_MN
               and (unicodedata.category(ch)[0] in "LN"
                    or unicodedata.category(ch) == "So")
               for ch in set(text))


@pytest.mark.parametrize("lo", range(0, 0x110000, 0x10000))
def test_inert_visible_match_oracle_every_plane(lo):
    # Every codepoint, chunked by plane: the derived BMP classes and
    # the supplementary cache must not turn hostile into inert or
    # invisible into visible anywhere.
    chunk = "".join(chr(cp) for cp in range(lo, min(lo + 0x10000, 0x110000)))
    assert l1._inert(chunk) == _old_inert(chunk)
    assert l1._has_visible(chunk) == _old_visible(chunk)


@pytest.mark.parametrize("text", [
    "fact\u200bnote",            # ZWSP (Cf) inside BMP flood shape
    "fact\ue000note",            # private use (Co)
    "fact\u20ddnote",            # enclosing mark (Me) drops
    "fact\U000e0100note",        # supplementary variation selector
    "fact\U000f0000note",        # supplementary private use
    "😀 fact", "\u2800\u3164", "... $ ___", "",
    "".join(chr(0x4E00 + i) for i in range(2000)),   # distinct CJK
    "".join(chr(0x10000 + i) for i in range(2000)),  # distinct plane 1
])
def test_flood_shapes_match_oracle(text):
    assert l1._inert(text) == _old_inert(text)
    assert l1._has_visible(text) == _old_visible(text)


def test_hostile_glyph_inside_distinct_flood_still_rewrites():
    flood = "".join(chr(0x4E00 + i) for i in range(5000))
    poisoned = flood[:2500] + "\u200b\ue000\u20dd" + flood[2500:]
    out = l1._inert(poisoned)
    assert "\u200b" not in out and "\ue000" not in out
    assert "\u20dd" not in out
    assert out == _old_inert(poisoned)


def test_glyph_caches_are_bounded():
    # A flood of ever-new supplementary glyphs cannot grow the
    # caches without bound (clear-on-full at the cap).
    for base in range(0x10000, 0x10000 + 3 * l1._GLYPH_CACHE_CAP, 4096):
        l1._inert("".join(chr(base + i) for i in range(4096)))
        l1._has_visible("".join(chr(base + i) for i in range(4096)))
    assert len(l1._GLYPH_ACTION_CACHE) <= l1._GLYPH_CACHE_CAP
    assert len(l1._GLYPH_VISIBLE_CACHE) <= l1._GLYPH_CACHE_CAP


def test_distinct_glyph_flood_speed():
    # 100 rows of 10k distinct CJK glyphs: old per-glyph
    # classification needed ~0.9s for _inert alone; the derived
    # BMP bitmap class settles each row in one C scan.
    row = "".join(chr(0x4E00 + i) for i in range(10_000))
    start = time.perf_counter()
    for _ in range(100):
        assert l1._inert(row) == row
        assert l1._has_visible(row) is True
    assert time.perf_counter() - start < 0.5


def test_mixed_script_digest_still_folds_minority_twin():
    assert l1._text_digest("f\u0430ct") == l1._text_digest("fact")
    assert l1._text_digest("пaмять") == l1._text_digest("память")
    # Greek-majority word with Latin o folds back to Greek.
    assert l1._text_digest("oμάδα έτοιμη") == l1._text_digest("ομάδα έτοιμη")
