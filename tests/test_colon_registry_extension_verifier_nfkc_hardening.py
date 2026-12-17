"""Colon-registry extension + verifier NFKC twin hardening.

Probed 2026-12-16: IDENTIFIER_COLON_LOOKALIKES held only U+2236,
U+A789, U+02F8, U+0589. The remaining Unicode colon shapes --
modifier triangular U+02D0/U+02D1, two-dot U+205A, tricolon
U+205D, Syriac U+0703-U+0709, Ethiopic U+1365/U+1366, Mongolian
U+1804, Z-notation U+2982, triple-colon U+2AF6, Bamum U+A6F4,
runic U+16EC, superscript triangular U+10781/U+10782, cuneiform
U+12471/U+12472, signwriting U+1DA8A -- were accepted by every
identifier guard beside the honest ASCII colon id ("123<twin>456"
next to "123:456"), minting a parallel recipient/model/scope/
source partition. Five modules also kept hand-typed copies of
the old four-glyph set (context_guard, types, gateway,
task_registry, memory_ops caller side), so extending the centre
alone would have left them behind.

Separately, verifier._plain_id was the only identifier guard
without an NFKC-stability check: fullwidth/small/vertical colon
(U+FF1A/U+FE55/U+FE13), fullwidth slash/backslash/bracket,
superscript digits and ellipsis attested verbatim as
owner_scope/source_id/conflict_key/supersedes, dodging exact
DAG/conflict grouping; path/bracket/box look-alikes (all
NFKC-stable) passed too. Honest ASCII ":" (and "/" in verifier
source ids), Cyrillic and NFC accents stay legal. Free-text
surfaces are not identifiers and stay free.
"""
import pytest

from core import (
    access_gate, agent_v6, context_guard, contracts_v6, embeddings,
    erasure_guard, gateway, memory_doctor, memory_ops, task_registry,
    types, verifier,
)
from core.text_utils import IDENTIFIER_COLON_LOOKALIKES

NEW_TWINS = [
    "\u02d0", "\u02d1", "\u205a", "\u205d",
    "\u0703", "\u0704", "\u0705", "\u0706", "\u0707", "\u0708", "\u0709",
    "\u1365", "\u1366", "\u1804", "\u2982", "\u2af6", "\ua6f4",
    "\u16ec", "\U00010781", "\U00010782", "\U00012471", "\U00012472",
    "\U0001da8a",
]

RAISING = [
    lambda v: access_gate.validate_plain_id(v, "id"),
    lambda v: erasure_guard._clean_id(v, "owner_id"),
    lambda v: agent_v6._plain_label(v, "doc_id"),
    lambda v: contracts_v6._plain_str(v, "real_source_id", 512, label=True),
    lambda v: gateway._plain(v, "branch"),
    lambda v: memory_ops._clean_id(v, "user_id"),
]
INERT = [
    embeddings._inert,
    memory_doctor._is_clean_model_name,
    memory_ops._stored_id,
    verifier._plain_id,
    context_guard._inert_id,
]


def test_registry_covers_new_colon_shapes():
    for twin in NEW_TWINS:
        assert twin in IDENTIFIER_COLON_LOOKALIKES


@pytest.mark.parametrize("twin", NEW_TWINS)
def test_raising_guards_refuse_new_colon_twins(twin):
    for guard in RAISING:
        with pytest.raises(ValueError):
            guard(f"123{twin}456")


@pytest.mark.parametrize("twin", NEW_TWINS)
def test_inert_guards_refuse_new_colon_twins(twin):
    for guard in INERT:
        assert guard(f"123{twin}456") in (None, False)


@pytest.mark.parametrize("twin", NEW_TWINS)
def test_hardcoded_surfaces_refuse_new_colon_twins(twin):
    # types strict labels raise; task_registry degrades to "_".
    with pytest.raises(ValueError):
        types._clean_labels([f"123{twin}456"], name="source_ids")
    assert twin not in task_registry._clean_label(f"123{twin}456")


@pytest.mark.parametrize("twin", [
    "\uff1a", "\ufe55", "\ufe13", "\uff0f", "\uff3c", "\uff3b",
    "\u00b2", "\u2074", "\u2026", "\u2044", "\u3010", "\u2500",
    "\u2502", "\u2588",
])
def test_verifier_refuses_nfkc_and_lookalike_twins(twin):
    assert verifier._plain_id(f"123{twin}456") is False
    with pytest.raises(ValueError):
        verifier.HighlanderVerifier(owner_scope=f"velan{twin}dev")


def test_stored_id_refuses_box_and_path_lookalikes():
    for twin in ("\u2500", "\u2502", "\u2044", "\u3010"):
        assert memory_ops._stored_id(f"u{twin}1") is None


def test_honest_ids_stay_legal():
    for guard in RAISING + INERT:
        assert guard("velan:x")
        assert guard("велан")
    assert verifier._plain_id("123/456")
    assert verifier._plain_id("café")
    assert memory_ops._stored_id("ep:1") == "ep:1"
    assert types._clean_labels(["ep:1"], name="source_ids") == ["ep:1"]
