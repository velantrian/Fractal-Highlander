"""Multi-glyph/caps FP-FN matrix pinning + supplementary flood отсечение.

Measured 2026-12-16 22:35 CET (Gemini curator task; probe
hidden_files/multiglyph-caps-matrix-supplementary-flood-probe-
2026-12-16-2235.py) on realistic RU+EN texts -- dialogue, mixed
terminology, code. Merged/total per category:

  HONEST_PROSE distinct        33 pairs: L1 digest 0, L1 id 0,
                               identity 0/858, backup 0, token 0
  HONEST_CODE identifier       9 pairs: L1 digest 9, L1 id 9 (FP
                               residual, fail-closed dedupe only),
                               identity 0/234, backup 0, token 1
                               (wave_1 inside vvave_1 subword)
  TWIN_PURE_ALPHA respelling   16 pairs: merged 0 on every surface
                               (FN by standing judgement)
  TWIN_IDENTIFIER respelling   7 pairs: L1 digest/id 7 (TP),
                               identity 0/182, backup 0, token 1
  CAPS_TWIN same word          10 pairs: L1 digest/id 10, token 10,
                               identity 210/260, backup 8 -- the
                               two RU pairs (память/ПАМЯТЬ) merge
                               only in memory_lifecycle: upper
                               Cyrillic lookalikes fold to Latin,
                               lower Cyrillic stays Cyrillic.
                               Known lower-Cyrillic divergence,
                               pinned here, NOT smoothed.
  CAPS_CODE distinct           8 pairs: merged 8 on L1/identity/
                               backup (case-insensitive identity
                               is deliberate; Admin/admin in code
                               is the FP residual), token 3
  EXOTIC_TWIN smallcaps/fullw. 4 pairs: L1 digest 4, L1 id 0,
                               identity 34/104 (fullwidth 17/26,
                               small-caps 0/26), backup 2, token 2
  Paragraph RU+EN dialogue: honest cluster->duster swap distinct,
  pure-alpha learning->leaming distinct, identifier admin-1->
  adrnin-1 merged, caps память->ПАМЯТЬ merged in L1 digest.

Semantics unchanged by this file: multi-glyph pure-alpha/identity
folding and caps semantics are Велан's judgement. What changed is
speed only: supplementary-dense rows (~5.7ms/10k warm inert+visible
before) now settle through an exact category proof (categories in
_KEEP_CATEGORIES + no special glyph => every glyph keeps; no L/N/So
category => nothing visible; L/N/So without special glyph =>
visible), verified over all codepoints in the probe. Inconclusive
or hostile rows fall back to the per-glyph path -- recall identical,
pinned against the per-glyph oracle below.
"""
import unicodedata

import pytest

import layers.l1_consolidation as l1
from core.access_gate import _identity_key as access_key
from core.backup_manifest import _fold_path
from core.config import _group_identity_key as config_key
from core.memory_lifecycle import _identity_key as lifecycle_key
from core.observer import _identity_key as observer_key

IDENTITY_SAMPLE = [access_key, config_key, observer_key]


# --- matrix pinning: honest distinct stays distinct in prose ---

@pytest.mark.parametrize("a,b", [
    ("заметка: проверь burn перед обедом", "заметка: проверь bum перед обедом"),
    ("please check the modern build", "please check the modem build"),
    ("cluster nodes are ready", "duster nodes are ready"),
    ("clear the cache please", "dear the cache please"),
    ("clock tower at noon", "dock tower at noon"),
])
def test_honest_prose_distinct_in_digest(a, b):
    assert l1._text_digest(a) != l1._text_digest(b)


@pytest.mark.parametrize("a,b", [
    ("burn2 = load_logs()", "bum2 = load_logs()"),
    ("clear_cache_1()", "dear_cache_1()"),
    ("cluster_1 nodes", "duster_1 nodes"),
    ("modern2 build", "modem2 build"),
])
def test_honest_identifier_code_merges_in_l1_only(a, b):
    # FP residual, fail-closed in L1 dedupe only; identity keys keep
    # the honest code names distinct.
    assert l1._text_digest(a) == l1._text_digest(b)
    for key in IDENTITY_SAMPLE:
        assert key(a.split()[0]) != key(b.split()[0])


@pytest.mark.parametrize("a,b", [
    ("admin access granted", "adrnin access granted"),
    ("learning rate schedule", "leaming rate schedule"),
    ("workflow finished", "vvorkflow finished"),
    ("память и learning вместе", "память и leaming вместе"),
])
def test_pure_alpha_twin_distinct_everywhere(a, b):
    # FN by standing judgement: folding pure-alpha would merge
    # honest burn/bum, clear/dear. Pinned, not a hole to close here.
    assert l1._text_digest(a) != l1._text_digest(b)
    focus = next((x, y) for x, y in zip(a.split(), b.split()) if x != y)
    for key in IDENTITY_SAMPLE:
        assert key(focus[0]) != key(focus[1])


@pytest.mark.parametrize("a,b", [
    ("admin-1 access granted", "adrnin-1 access granted"),
    ("password2 rotated", "passvvord2 rotated"),
    ("learning_rate2 schedule", "leaming_rate2 schedule"),
])
def test_identifier_twin_merges_in_l1_not_identity(a, b):
    assert l1._text_digest(a) == l1._text_digest(b)
    for key in IDENTITY_SAMPLE:
        assert key(a.split()[0]) != key(b.split()[0])


@pytest.mark.parametrize("a,b", [
    ("admin access", "ADMIN access"),
    ("observer смотрит", "OBSERVER смотрит"),
    ("память системы", "ПАМЯТЬ системы"),
    ("MemoryOps recall", "MEMORYOPS recall"),
])
def test_caps_twin_merges_in_l1_digest(a, b):
    assert l1._text_digest(a) == l1._text_digest(b)


def test_ru_caps_identity_divergence_pinned():
    # память/ПАМЯТЬ: L1 merges (casefold), identity sample keeps
    # distinct (upper Cyrillic folds to Latin, lower stays), only
    # memory_lifecycle merges, backup keeps distinct. Known
    # lower-Cyrillic divergence -- Велан's judgement to align.
    for key in IDENTITY_SAMPLE:
        assert key("память") != key("ПАМЯТЬ")
    assert lifecycle_key("память") == lifecycle_key("ПАМЯТЬ")
    assert _fold_path("память") != _fold_path("ПАМЯТЬ")
    # EN caps merge in every identity key.
    for key in IDENTITY_SAMPLE + [lifecycle_key]:
        assert key("admin") == key("AdMiN")


@pytest.mark.parametrize("a,b", [
    ("Admin = make_admin()", "admin = make_admin()"),
    ("API = client()", "api = client()"),
    ("Observer = start()", "observer = start()"),
])
def test_caps_code_distinct_merges_pinned(a, b):
    # Case-insensitive identity/digest is deliberate; case-distinct
    # code names are the FP residual, pinned either way.
    assert l1._text_digest(a) == l1._text_digest(b)
    for key in IDENTITY_SAMPLE:
        assert key(a.split()[0]) == key(b.split()[0])


def test_paragraph_ru_en_dialogue_matrix():
    para = ("Велан: проверь learning rate и cluster, admin-1 дал "
            "доступ, память observer чиста. Эсира: workflow закончу.")
    assert l1._text_digest(para) != l1._text_digest(
        para.replace("cluster", "duster"))       # honest swap
    assert l1._text_digest(para) != l1._text_digest(
        para.replace("learning", "leaming"))     # pure-alpha twin
    assert l1._text_digest(para) == l1._text_digest(
        para.replace("admin-1", "adrnin-1"))     # identifier twin
    assert l1._text_digest(para) == l1._text_digest(
        para.replace("память", "ПАМЯТЬ"))        # caps shout


# --- supplementary flood: exact отсечение, recall unchanged ---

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


FLOOD_ROWS = [
    "".join(chr(0x20000 + i) for i in range(10000)),   # plane2 CJK clean
    "".join(chr(0x10000 + i) for i in range(10000)),   # plane1 mixed/hostile
    "".join(chr(0xF0000 + i) for i in range(10000)),   # private use
    "😀" * 10000,                                       # emoji repeat
    "".join(chr(0x20000 + i) for i in range(9999)) + "\U000e0100",  # VS tail
    "".join(chr(0x20000 + i) for i in range(9999)) + "\U00013441",  # blank
    "😀" * 9999 + "\U000f0000",                         # private tail
    "".join(chr(0xF0000 + i) for i in range(9999)) + "😀",  # visible tail
    "\U00013441" * 5000 + "😀" * 5000,                  # blank + visible
    ("память observer 😀 выводы. " * 400)[:10000],     # sparse supp
    "😀" * 512 + "память и observer " * 500,            # dense prefix only
    "память и observer " * 500 + "😀" * 512,            # dense suffix only
]


@pytest.mark.parametrize("row", FLOOD_ROWS)
def test_supplementary_flood_matches_oracle(row):
    assert l1._inert(row) == _old_inert(row)
    assert l1._has_visible(row) == _old_visible(row)


def test_clean_supplementary_flood_skips_glyph_classification():
    # Deterministic отсечение proof (no timing assert): a clean
    # dense row settles by category proof, so the per-glyph cache
    # is never populated. Before: 10k distinct classifications.
    l1._GLYPH_ACTION_CACHE.clear()
    row = "".join(chr(0x20000 + i) for i in range(10000))
    assert l1._inert(row) == row
    assert len(l1._GLYPH_ACTION_CACHE) == 0
    l1._GLYPH_ACTION_CACHE.clear()
    assert l1._inert("😀" * 10000) == "😀" * 10000
    assert len(l1._GLYPH_ACTION_CACHE) == 0


def test_invisible_supplementary_flood_visible_decision_bounded():
    # Private-use flood: category proof decides False after the
    # 64-glyph sample instead of classifying all 10k distinct.
    l1._GLYPH_VISIBLE_CACHE.clear()
    row = "".join(chr(0xF0000 + i) for i in range(10000))
    assert l1._has_visible(row) is False
    assert len(l1._GLYPH_VISIBLE_CACHE) <= 64


def test_hostile_supplementary_tail_still_rewrites():
    # Recall: one hostile glyph at the tail of a clean dense flood
    # must still rewrite -- the category proof must not skip it.
    row = "".join(chr(0x20000 + i) for i in range(9999)) + "\U000e0100"
    assert "\U000e0100" not in l1._inert(row)
    row = "".join(chr(0x20000 + i) for i in range(9999)) + "\U000f0000"
    assert "\U000f0000" not in l1._inert(row)
    row = "😀" * 9999 + "\U00013441"  # supplementary blank -> space
    assert l1._inert(row).endswith(" ")


def test_str_subclass_cannot_forge_category_proof():
    class Lying(str):
        def __iter__(self):
            return iter("😀" * 10000)

    row = Lying("".join(chr(0xF0000 + i) for i in range(10000)))
    # Exact-str gate: falls back to the per-glyph path over the
    # stored characters, private-use still rewrites to spaces.
    assert l1._inert(row) == " " * 10000
    assert l1._has_visible(row) is False


def test_category_proof_exact_over_supplementary_planes():
    # The отсечение proof itself, every supplementary codepoint:
    # keep-category + non-special => KEEP; visible <=> L/N/So and
    # non-special. If a future registry edit breaks this, the fast
    # path would lose recall -- fail here first.
    for cp in range(0x10000, 0x110000):
        ch = chr(cp)
        cat = unicodedata.category(ch)
        if cat in l1._KEEP_CATEGORIES and ch not in l1._SPECIAL_GLYPHS:
            assert l1._glyph_inert_action(ch) is l1._KEEP, hex(cp)
        if ch not in l1._SPECIAL_GLYPHS:
            assert l1._glyph_visible(ch) == (
                cat[0] in "LN" or cat == "So"), hex(cp)
