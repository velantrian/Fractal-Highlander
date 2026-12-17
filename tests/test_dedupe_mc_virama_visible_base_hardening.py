"""Mc-virama twins + symbol/invisible phantoms in queries/dedupe.

Probed 2026-12-15: the 9 Mc viramas minted a twin uuid (an episode
counted as a duplicate of itself) and a twin group_id hiding real
duplicates; bare "$"/"€" (Sc) attested a phantom id; invisible-only
or punctuation-only bodies grouped as duplicates of the empty
fingerprint despite the empty-body exclusion.
"""
import pytest

from queries.dedupe import _clean_id, duplicate_groups

VIRAMAS = [
    "\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
]


def row(uuid, group="g", text="hello world"):
    return {"uuid": uuid, "group_id": group, "text": text}


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_uuid_twin_refused(virama):
    assert _clean_id("ep1" + virama) is None
    assert duplicate_groups([row("ep1"), row("ep1" + virama)]) == []


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_group_twin_cannot_hide_duplicates(virama):
    assert _clean_id("group" + virama) is None
    assert _clean_id("unknown" + virama) is None
    eps = [row("a1"), row("a2", group="g" + virama)]
    assert duplicate_groups(eps) == []


@pytest.mark.parametrize("phantom", ["$", "€", "£", "...", "!!!", "---"])
def test_symbol_phantom_id_refused(phantom):
    assert _clean_id(phantom) is None


@pytest.mark.parametrize("text", [
    "\u200b\u200b", "\u2800", "\u115f", "...", "$", "\ua953", "\u20d0", "   ",
])
def test_phantom_body_not_a_duplicate(text):
    eps = [row("a1", text=text), row("a2", text=text)]
    assert duplicate_groups(eps) == []


def test_honest_ids_and_bodies_kept():
    assert _clean_id("ep-1") == "ep-1"
    assert _clean_id("Велан-1") == "Велан-1"
    assert _clean_id("café") == "café"
    assert _clean_id("$100") == "$100"
    assert _clean_id("☀") == "☀"
    assert _clean_id("का") == "का"  # visible Mc vowel sign on a base
    eps = [row("a1", text="☀"), row("a2", text="☀")]
    assert len(duplicate_groups(eps)) == 1
    eps = [row("a1"), row("a2")]
    assert len(duplicate_groups(eps)) == 1
