"""Pinning contract: lower-Cyrillic + NFKC-split divergences, 25 surfaces.

Audit 2026-12-16 (Gemini curator cycle 20:50 CET; probe
hidden_files/lower-cyrillic-nfkc-divergence-probe-2026-12-16-2050.py):
the full matrix over the 24 identity keys + backup_manifest._fold_path
shows MORE divergence than the rare-glyph contract pinned (it covered
lower-case в/к/м/н/т and one NFKC exemplar, fullwidth ａ, over the 24
keys only):

* Lower-case: memory_lifecycle ALONE folds 9 pairs -- в->b, к->k, м->m,
  н->h, т->t, ԁ->d, ё->e, β->b, μ->u. The other 23 lower Cyrillic/Greek
  pairs (а е о р с у х і ј ѕ һ, α ε η ι κ ν ο ρ τ υ χ ω) fold in all 25
  surfaces; all 27 upper pairs fold in all 25.
* NFKC: 8 keys do not NFKC-fold (access_gate, config, custom_entities,
  dedupe_review, identity, observer, safe_graphiti, types); 17 surfaces
  do (incl. backup paths). The split is exemplar-dependent: fullwidth,
  circled, superscript, roman, math-bold/script, halfwidth-katakana and
  fraction twins diverge, while ligatures (ﬁ/ﬀ), Kelvin K, Angstrom Å
  and micro µ fold in ALL 25 -- casefold alone already maps those, so
  "no NFKC" does not mean "no compatibility fold" there. Several of the
  8 also refuse NFKC-unstable ids at their entry validation
  (access_gate/config/identity/safe_graphiti/types), so part of the
  key-level split is unreachable through those doors.

Semantics are NOT aligned here: whether memory_lifecycle's extra lower
folds spread to the other surfaces (or are removed), and whether the 8
keys gain NFKC, is Велан's judgement (recorded 2026-12-16). This file
pins CURRENT behaviour exactly, so any future alignment is a deliberate
change with failing tests to update, never silent drift. Aligning lower
folds everywhere would merge honest ids differing only as в/b-style
lower twins in 24 more surfaces (fail-closed refusals/merges); removing
them from memory_lifecycle would reopen its twin-candidate double count.
Adding NFKC to the 8 keys would merge fullwidth/circled/math twins
there (some currently refused at entry, some distinct); removing NFKC
from the 17 would reopen compatibility twins in dedupe/erasure paths.
"""
import importlib

import pytest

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
]
KEYS = {name: getattr(importlib.import_module(f"core.{name}"), func)
        for name, func in MODULES}
from core.backup_manifest import _fold_path  # noqa: E402

KEYS["backup_manifest"] = lambda s: _fold_path(s + ".txt")  # noqa: E731

# Folded by memory_lifecycle alone (1/25); distinct in the other 24.
LOWER_DIVERGENT = [
    ("в", "b"), ("к", "k"), ("м", "m"), ("н", "h"), ("т", "t"),
    ("ԁ", "d"), ("ё", "e"), ("β", "b"), ("μ", "u"),
]
# Folded in all 25 surfaces.
LOWER_UNIFORM = [
    ("а", "a"), ("е", "e"), ("о", "o"), ("р", "p"), ("с", "c"),
    ("у", "y"), ("х", "x"), ("і", "i"), ("ј", "j"), ("ѕ", "s"),
    ("һ", "h"), ("α", "a"), ("ε", "e"), ("η", "n"), ("ι", "i"),
    ("κ", "k"), ("ν", "v"), ("ο", "o"), ("ρ", "p"), ("τ", "t"),
    ("υ", "u"), ("χ", "x"), ("ω", "w"),
]
UPPER_UNIFORM = [
    ("А", "A"), ("В", "B"), ("Е", "E"), ("К", "K"), ("М", "M"),
    ("Н", "H"), ("О", "O"), ("Р", "P"), ("С", "C"), ("Т", "T"),
    ("Х", "X"), ("Ѕ", "S"), ("І", "I"), ("Ј", "J"), ("Α", "A"),
    ("Β", "B"), ("Ε", "E"), ("Η", "H"), ("Ι", "I"), ("Κ", "K"),
    ("Μ", "M"), ("Ν", "N"), ("Ο", "O"), ("Ρ", "P"), ("Τ", "T"),
    ("Χ", "X"), ("Ζ", "Z"),
]
NO_NFKC = {"access_gate", "config", "custom_entities", "dedupe_review",
           "identity", "observer", "safe_graphiti", "types"}
# NFKC twins folded by 17/25, distinct in the NO_NFKC eight.
NFKC_DIVERGENT = [
    ("ａ", "a"), ("Ａ", "A"), ("①", "1"), ("Ⓐ", "A"), ("²", "2"),
    ("Ⅳ", "IV"), ("𝐚", "a"), ("𝒂", "a"), ("ｶ", "カ"), ("½", "1⁄2"),
]
# Compatibility twins folded in ALL 25 (casefold already maps them),
# including the eight keys without an NFKC step.
NFKC_UNIFORM = [
    ("ﬁ", "fi"), ("ﬀ", "ff"), ("K", "K"), ("Å", "Å"), ("µ", "μ"),
]


def test_surface_count_is_25():
    assert len(KEYS) == 25
    assert NO_NFKC <= set(KEYS)


@pytest.mark.parametrize("cyr,lat", LOWER_DIVERGENT)
def test_lower_divergent_folds_in_memory_lifecycle_alone(cyr, lat):
    for name, key in KEYS.items():
        assert (key(f"x{cyr}9") == key(f"x{lat}9")) == \
            (name == "memory_lifecycle"), name


@pytest.mark.parametrize("cyr,lat", LOWER_UNIFORM + UPPER_UNIFORM)
def test_lower_and_upper_uniform_pairs_fold_everywhere(cyr, lat):
    for name, key in KEYS.items():
        assert key(f"x{cyr}9") == key(f"x{lat}9"), name


@pytest.mark.parametrize("twin,plain", NFKC_DIVERGENT)
def test_nfkc_divergent_exemplars_split_17_8(twin, plain):
    for name, key in KEYS.items():
        assert (key(f"x{twin}9") == key(f"x{plain}9")) == \
            (name not in NO_NFKC), name


@pytest.mark.parametrize("twin,plain", NFKC_UNIFORM)
def test_nfkc_uniform_exemplars_fold_everywhere(twin, plain):
    # Ligature/Kelvin/Angstrom/micro: casefold folds them even where
    # the key has no NFKC step -- pinned so "add NFKC" reviews see
    # these were never part of the split.
    for name, key in KEYS.items():
        assert key(f"x{twin}9") == key(f"x{plain}9"), name
