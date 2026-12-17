"""Multi-glyph + mixed-case (caps-evasion) contract, probed 2026-12-16.

Gemini-curator cycle 21:05 CET: adversarial set for (1) multi-glyph
rn/m, cl/d, vv/w, (2) Georgian/Lisu/Osage/Deseret lookalikes,
(3) mixed-case evasions of the caps/casefold heuristic, over every
identity surface (26 skeleton keys + backup paths + erasure token
hashes). Probe: hidden_files/multiglyph-rare-mixedcase-probe-
2026-12-16-2105.py.

Result: no fail-open hole left to close in this slice -- parallel
cycles the same evening expanded IDENTITY_RARE_GLYPH_SKELETON to the
whole _LOOKALIKE_MANUAL (282 glyphs incl. Georgian/Lisu/Osage/
Deseret/Runic/Tifinagh/Warang/Vai/Bamum/Miao/Canadian) and pinned
multi-glyph distinctness in
test_rare_glyph_multiglyph_skeleton_contract_hardening.py.

What was NOT pinned anywhere: mixed case. Every identity key
casefolds, so a mixed-case respelling ("aCe", "AdMiN") is the SAME
source as its plain spelling in all 26 modules and backup paths --
caps variation cannot mint a second visually-identical source, and
an erased token still shares a hash with its SHOUTED/mixed copy.
Pinned here so a future case-sensitive key is a deliberate decision
with failing tests, never silent drift.

Standing judgements NOT changed here (Велан's word required):
multi-glyph rn/m, cl/d, vv/w stay distinct everywhere, including
erasure token hashes ("passvvord" does not share with "password",
"adrnin" not with "admin") -- folding them would merge honest ids
"burn"/"bum", "clear"/"dear", "vvave"/"wave". Caps semantics and
lower-Cyrillic/NFKC alignment likewise untouched.
"""
import importlib
from unittest.mock import Mock

import pytest

from core.backup_manifest import _fold_path
from core.erasure_guard import token_hashes
from core.memory_ops import MemoryOps
from tests.test_rare_glyph_multiglyph_skeleton_contract_hardening import KEYS

MIXED_CASE_TWINS = [
    ("ace", "ACE"), ("ace", "aCe"), ("Ace", "aCE"),
    ("admin", "ADMIN"), ("admin", "AdMiN"), ("scope1", "ScOpE1"),
    ("log1", "LOG1"), ("owner", "OwNeR"),
]

# Mixed-case multi-glyph spellings stay distinct from the single
# glyph in every case combination (judgement, pinned).
MULTI_GLYPH_MIXED_DISTINCT = [
    ("Rn", "m"), ("rN", "M"), ("RN", "m"), ("rn", "M"),
    ("Cl", "d"), ("cL", "D"), ("CL", "d"), ("cl", "D"),
    ("Vv", "w"), ("vV", "W"), ("VV", "w"), ("vv", "W"),
    ("BuRn", "BuM"), ("ClEaR", "DeAr"), ("VvAvE", "WaVe"),
]


@pytest.mark.parametrize("module", sorted(KEYS))
@pytest.mark.parametrize("a,b", MIXED_CASE_TWINS)
def test_mixed_case_twin_collides_in_every_module(module, a, b):
    assert KEYS[module](a) == KEYS[module](b)


@pytest.mark.parametrize("a,b", MIXED_CASE_TWINS)
def test_mixed_case_twin_collides_in_backup_paths(a, b):
    assert _fold_path(f"{a}.txt") == _fold_path(f"{b}.txt")


@pytest.mark.parametrize("module", sorted(KEYS))
@pytest.mark.parametrize("a,b", MULTI_GLYPH_MIXED_DISTINCT)
def test_mixed_case_multi_glyph_stays_distinct(module, a, b):
    assert KEYS[module](a) != KEYS[module](b)


@pytest.mark.parametrize("a,b", MULTI_GLYPH_MIXED_DISTINCT)
def test_mixed_case_multi_glyph_distinct_in_backup_paths(a, b):
    assert _fold_path(a) != _fold_path(b)


def test_mixed_case_twin_scopes_refused_multi_glyph_legal():
    ops = MemoryOps(Mock(), "owner")
    with pytest.raises(ValueError, match="twin"):
        ops._resolve_scopes(["admin", "AdMiN"])
    assert ops._resolve_scopes(["BuRn", "BuM", "VvAvE", "WaVe"]) == \
        ["BuRn", "BuM", "VvAvE", "WaVe"]


@pytest.mark.parametrize("erased,copy", [
    ("secretword", "SECRETWORD"),
    ("secretword", "SeCrEtWoRd"),
    ("password", "PaSsWoRd"),
])
def test_token_hashes_mixed_case_copy_shares(erased, copy):
    assert set(token_hashes(erased)) & set(token_hashes(copy))


@pytest.mark.parametrize("erased,copy", [
    ("password", "passvvord"),   # vv/w multi-glyph: judgement
    ("admin", "adrnin"),         # rn/m multi-glyph: judgement
    ("clearword", "dearword"),   # cl/d multi-glyph: judgement
])
def test_token_hashes_multi_glyph_copy_stays_distinct(erased, copy):
    # Pinned judgement: multi-glyph folding in token hashes would
    # need Велан's word; today the copy shares no hash.
    assert not (set(token_hashes(erased)) & set(token_hashes(copy)))
