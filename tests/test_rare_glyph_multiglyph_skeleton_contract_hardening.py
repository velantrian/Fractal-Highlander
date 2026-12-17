"""Rare-glyph + multi-glyph skeleton contract across closed modules.

Probed 2026-12-16 (Страж: 29/29 twin scope pairs not refused): the
identity skeletons in Observer/access_gate/config/gateway/memory_ops
and kin folded Cyrillic/Greek twins only, so pure-script respellings
("ace" beside Coptic "ⲁⲥⲉ", "hou" beside Armenian "հօս", "ACE"
beside Cherokee "ᎪᏟᎬ", "l1" beside palochka "ӏ1") attested as two
visually identical sources in all 21 then-closed skeleton modules --
98/98 Armenian/Coptic/Cherokee/palochka glyphs, 2058 holes.
Four more modules closed by parallel cycles the same hour
(chat_persistence/conversation_buffer/identity/ingest_atomicity)
joined the same registry; the contract now covers 25 surfaces.

Fix: one central registry in core.text_utils
(IDENTITY_RARE_GLYPH_SKELETON, derived from the UTS #39
single-letter Latin targets _LOOKALIKE_MANUAL already adopted, plus
palochka U+04C0/U+04CF -> I/l), merged into every local skeleton
table instead of copied per module. This file is the unified
contract: every glyph twins its Latin letter in every module.

Multi-glyph rn/m, cl/d, vv/w stay DISTINCT in every module -- the
standing judgement, pinned here so a future fold is a deliberate
decision with failing tests to update, never a silent drift:
honest ids "burn"/"bum", "clear"/"dear", "vvave"/"wave" are two
sources, not one.

Documented divergences between modules (probed, NOT smoothed here):
memory_lifecycle also folds lower-case Cyrillic в/к/м/н/т to
b/k/m/h/t where the other modules fold only the capitals; NFKC runs
in most keys but not in access_gate/config/custom_entities/
dedupe_review/observer/safe_graphiti/types; observer alone folds hyphen twins.
"""
import importlib
from unittest.mock import Mock

import pytest

from core.erasure_guard import token_hashes
from core.memory_ops import MemoryOps
from core.text_utils import IDENTITY_RARE_GLYPH_SKELETON

MODULES = [
    ("access_gate", "_identity_key"),
    ("chat_persistence", "_identity_key"),
    ("conversation_buffer", "_identity_key"),
    ("identity", "_identity_key"),
    ("ingest_atomicity", "_identity_key"),
    ("config", "_group_identity_key"),
    ("custom_entities", "_list_identity_key"),
    ("dedupe_review", "_identity_key"),
    ("derived_graph", "_identity_key"),
    ("erasure_guard", "_identity_key"),
    ("erasure_recovery", "_identity_key"),
    ("gateway", "_identity_key"),
    ("memory_lifecycle", "_identity_key"),
    ("memory_ops", "_identity_key"),
    ("migrations", "_identity_key"),
    ("observer", "_identity_key"),
    ("persist_outcomes", "_identity_key"),
    ("provenance", "_source_identity_key"),
    ("provenance_persistence", "_source_identity_key"),
    ("read_receipts", "_identity_key"),
    ("recall_telemetry", "_identity_key"),
    ("safe_graphiti", "_identity_key"),
    ("settlement", "_uuid_identity_key"),
    ("types", "_identity_key"),
    ("late_writes", "_identity_key"),
    ("erasure_dry_run", "_skeleton_key"),
]
KEYS = {name: getattr(importlib.import_module(f"core.{name}"), func)
        for name, func in MODULES}
from core.backup_manifest import _fold_path  # noqa: E402

RARE = sorted(IDENTITY_RARE_GLYPH_SKELETON.items())

# Unlisted case partners whose casefold is a listed glyph stay
# DISTINCT: only shape-attested glyphs fold (Armenian Յ renders
# 3-like, not j-like, though յ folds to j; Cherokee ꭹ is not the
# Ꭹ/Y shape). Same judgement as lower-case Cyrillic в beside В/B.
CASE_PARTNERS = [
    ("\u0531", "w"), ("\u0533", "q"), ("\u0536", "q"), ("\u0540", "h"),
    ("\u0545", "j"), ("\u0548", "n"), ("\u054c", "n"), ("\u0551", "g"),
    ("\u0552", "i"), ("\u0554", "f"),
    ("\uab79", "Y"), ("\uab8d", "Y"), ("\uab92", "h"), ("\uab9b", "E"),
    ("\uab9f", "b"), ("\uaba5", "S"), ("\uabb7", "d"),
]

MULTI_GLYPH_DISTINCT = [
    ("rn", "m"), ("cl", "d"), ("vv", "w"),
    ("burn", "bum"), ("clear", "dear"), ("vvave", "wave"),
    ("RN", "M"), ("CL", "D"), ("VV", "W"),
]


def test_rare_registry_shape():
    assert len(IDENTITY_RARE_GLYPH_SKELETON) == 282  # whole manual + palochka
    assert IDENTITY_RARE_GLYPH_SKELETON["\u04c0"] == "I"  # palochka
    assert IDENTITY_RARE_GLYPH_SKELETON["\u04cf"] == "l"
    # Digit targets never fold: a quantity must not become another.
    assert "\u0545" not in IDENTITY_RARE_GLYPH_SKELETON  # Յ -> 3
    assert "\u13ce" not in IDENTITY_RARE_GLYPH_SKELETON  # Ꮞ -> 4
    assert all(target.isalpha() and len(target) == 1
               for target in IDENTITY_RARE_GLYPH_SKELETON.values())


@pytest.mark.parametrize("module", sorted(KEYS))
@pytest.mark.parametrize(
    "glyph,target", RARE,
    ids=[f"U+{ord(glyph):04X}" for glyph, _ in RARE])
def test_rare_glyph_twins_latin_in_every_module(module, glyph, target):
    key = KEYS[module]
    assert key(f"x{glyph}9") == key(f"x{target}9")


@pytest.mark.parametrize(
    "glyph,target", RARE,
    ids=[f"U+{ord(glyph):04X}" for glyph, _ in RARE])
def test_rare_glyph_twins_latin_in_backup_paths(glyph, target):
    assert _fold_path(f"x{glyph}9.txt") == _fold_path(f"x{target}9.txt")


@pytest.mark.parametrize("module", sorted(KEYS))
@pytest.mark.parametrize(
    "glyph,target", CASE_PARTNERS,
    ids=[f"U+{ord(glyph):04X}" for glyph, _ in CASE_PARTNERS])
def test_rare_case_partner_stays_distinct(module, glyph, target):
    key = KEYS[module]
    assert key(f"x{glyph}9") != key(f"x{target}9")


@pytest.mark.parametrize("module", sorted(KEYS))
@pytest.mark.parametrize("a,b", MULTI_GLYPH_DISTINCT)
def test_multi_glyph_stays_distinct_in_every_module(module, a, b):
    # Standing judgement, pinned: rn/m, cl/d, vv/w are NOT folded.
    assert KEYS[module](a) != KEYS[module](b)


@pytest.mark.parametrize("a,b", MULTI_GLYPH_DISTINCT)
def test_multi_glyph_stays_distinct_in_backup_paths(a, b):
    assert _fold_path(a) != _fold_path(b)


# --- surface behaviour -------------------------------------------------

@pytest.mark.parametrize("pair", [
    ("ace", "ⲁⲥⲉ"),      # Coptic
    ("hou", "հօս"),      # Armenian
    ("ACE", "ᎪᏟᎬ"),      # Cherokee capitals
    ("ace", "\uab7a\uabaf\uab7c"),  # Cherokee small (casefolds up)
    ("l1", "ӏ1"),        # palochka
    ("o9", "օ9"),        # Armenian օ -> o -> 0
    ("s9", "Տ9"),        # Armenian Տ -> S (casefold տ unlisted)
])
def test_rare_twin_scopes_refused(pair):
    with pytest.raises(ValueError, match="twin"):
        MemoryOps(Mock(), "owner")._resolve_scopes(list(pair))


def test_multi_glyph_and_singleton_rare_scopes_stay_legal():
    ops = MemoryOps(Mock(), "owner")
    assert ops._resolve_scopes(
        ["burn", "bum", "clear", "dear", "vvave", "wave"]) == \
        ["burn", "bum", "clear", "dear", "vvave", "wave"]
    assert ops._resolve_scopes(["ⲁⲥⲉ"]) == ["ⲁⲥⲉ"]


@pytest.mark.parametrize("erased,copy", [
    ("secretword", "sⲉcretword"),   # Coptic ⲉ
    ("password", "passwօrd"),       # Armenian օ
    ("secretword", "Ꮪecretword"),   # Cherokee Ꮪ
    ("login", "ӏogin"),             # palochka
    ("shcretword", "sհcretword"),   # Armenian հ
    ("shcretword", "s\u10b9cretword"),  # Georgian
    ("secretword", "s\u025bcretword"),  # IPA epsilon
    ("secretword", "se\u03f2retword"),  # lunate sigma, NFKC -> final sigma
])
def test_token_hashes_rare_twin_spelling_shares(erased, copy):
    assert set(token_hashes(erased)) & set(token_hashes(copy))


# --- documented divergences (pinned, not smoothed) ---------------------

def test_divergence_memory_lifecycle_lower_cyrillic():
    # Only memory_lifecycle folds lower-case в/к/м/н/т; the rest fold
    # the capitals В/К/М/Н/Т only. Open judgement, recorded 2026-12-16.
    for cyr, lat in [("в", "b"), ("к", "k"), ("м", "m"),
                     ("н", "h"), ("т", "t")]:
        assert KEYS["memory_lifecycle"](f"{cyr}9") == \
            KEYS["memory_lifecycle"](f"{lat}9")
        for name, key in KEYS.items():
            if name != "memory_lifecycle":
                assert key(f"{cyr}9") != key(f"{lat}9"), name


def test_divergence_nfkc_split():
    no_nfkc = {"access_gate", "config", "custom_entities",
               "dedupe_review", "erasure_dry_run", "identity",
               "observer", "safe_graphiti", "types"}
    for name, key in KEYS.items():
        assert (key("ａ9") == key("a9")) == (name not in no_nfkc), name


def test_divergence_observer_hyphen_twins():
    # observer and conversation_buffer fold hyphen twins (separator
    # registry joined conversation_buffer 2026-12-16); the rest do not.
    folds = {"observer", "conversation_buffer"}
    for name, key in KEYS.items():
        assert (key("a-b") == key("a\u2010b")) == (name in folds), name


def test_every_skeleton_module_merges_rare_registry():
    """No stale copies: a future module copying the Cyrillic/Greek
    skeleton without the central rare-glyph registry fails here,
    instead of silently reopening the Armenian/Coptic/Cherokee/
    palochka twin hole in one surface."""
    import re
    from pathlib import Path
    core = Path(__file__).resolve().parent.parent / "core"
    offenders = []
    for path in sorted(core.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if re.search(r"^_\w*SKELETON_UPPER = str\.maketrans\(",
                     text, flags=re.M) \
                and "IDENTITY_RARE_GLYPH_SKELETON" not in text:
            offenders.append(path.name)
    assert not offenders, offenders
