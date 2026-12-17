"""Erasure dry-run: Mc-virama twins + punctuation/currency phantoms.

Nine Mc viramas/musical stems render as nothing after a Latin base, so
"personal" + U+A9C0 partitioned separately from the real group and the
report could call the real group untouched. Bare "$"/"€" (Sc) attested
phantom ids, and "..."/"$" labels attested kinds nobody can read.
"""
import pytest

import core.erasure_dry_run as dry
from core.erasure_scope import Area, Seed

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_id_is_not_inert(virama):
    assert dry._inert_id("personal" + virama) is None
    assert dry._inert_id(virama + "personal") is None
    assert dry._inert_id("uuid-1" + virama) is None
    assert dry._inert_id(virama) is None


@pytest.mark.parametrize("bad", ["$", "€", "£", "...", "---", "_", "···"])
def test_punctuation_currency_phantom_id_is_not_inert(bad):
    assert dry._inert_id(bad) is None


@pytest.mark.parametrize("good", ["personal", "Велан", "café", "$100", "☀",
                                  "का", "42", "group-🙂"])
def test_honest_ids_stay_inert(good):
    assert dry._inert_id(good) == good


@pytest.mark.parametrize("virama", VIRAMAS)
def test_inert_text_drops_viramas(virama):
    assert dry._inert_text("Person" + virama) == "Person"
    assert dry._inert_text(virama) == ""


@pytest.mark.parametrize("bad", ["...", "---", "$", "€", "_"])
def test_phantom_label_reads_unreadable(bad):
    assert dry._inert_text(bad) == ""


@pytest.mark.parametrize("good", ["Person", "café", "Велан", "$100", "☀",
                                  "का", "42", "love ❤️"])
def test_honest_labels_stay(good):
    assert dry._inert_text(good) == good


def test_groups_drop_virama_twin_and_phantom():
    assert dry._groups(["personal", "personal\ua9c0", "$"]) == ["personal"]


def install(monkeypatch, rows, area=None):
    async def fake_rows(graphiti, cypher, **params):
        for key, value in rows.items():
            if key in cypher:
                return [dict(r) if isinstance(r, dict) else r for r in value]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return Seed(uuid, "g", "")

    async def fake_area(graphiti, seed_obj):
        return area or Area()

    monkeypatch.setattr(dry, "_rows", fake_rows)
    monkeypatch.setattr(dry, "seed_from_node", fake_seed)
    monkeypatch.setattr(dry, "compute_area", fake_area)


GROUPS = {"RETURN DISTINCT e.group_id": [{"g": "personal"}, {"g": "safe"}]}


@pytest.mark.asyncio
async def test_virama_twin_group_cannot_make_real_group_untouched(monkeypatch):
    install(monkeypatch, {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted":
                          [{"uuid": "u1", "grp": "personal\ua9c0"}]})
    report = await dry.dry_run(object())
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == []
    assert report["flagged_episodes_skipped"][0]["reason"] == "IDENTITY_MALFORMED"


@pytest.mark.asyncio
async def test_currency_phantom_uuid_is_malformed(monkeypatch):
    install(monkeypatch, {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted":
                          [{"uuid": "$", "grp": "personal"}]})
    report = await dry.dry_run(object())
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == []
