"""L3 trust/twin hardening (2026-12-15 autonomous pass).

Probed: NFD entity/user twins minted parallel profile partitions beside
NFC; case-twin source ids double-counted provenance; list-subclass
containers invented source ids and driver records; a foreign owner-origin
episode carrying an l3_profile source_description was rendered as a
trusted L3 profile; _mark_l3_derived_origin accepted any row as
attestation; a datetime subclass isoformat() forged the header; a hung
driver hung the context path (no timeout).
"""
import asyncio
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import layers.l3_fractal as l3

TRUST = {"origin_class": "agent_derived", "authoritative_fact": False,
         "provenance_id": "prov-1"}


def _getter(record, monkeypatch):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def execute_query(query, **kwargs):
        assert "e.origin_class='agent_derived'" in query
        return NS(records=[record])

    return NS(driver=NS(execute_query=execute_query))


def test_nfd_twins_refused_not_canonicalised():
    assert l3._clean_entity("vel\u00e1n") == "vel\u00e1n"
    with pytest.raises(ValueError):
        l3._clean_entity("vela\u0301n")
    with pytest.raises(ValueError):
        l3._clean_identifier("vela\u0301n", "user_id")
    assert l3._clean_entity("Велан Atlas") == "Велан Atlas"


def test_source_ids_case_twins_and_evil_containers():
    assert l3._clean_source_ids(["U1", "u1", "U1"]) == ["U1"]

    class EvilList(list):
        def __iter__(self):
            return iter(["invented-1"])

    assert l3._clean_source_ids(EvilList(["real-1"])) == ["real-1"]


def test_exact_records_reads_storage_not_hooks():
    class EvilRecords(list):
        def __len__(self):
            return 1

        def __iter__(self):
            return iter([{"uuid": "forged"}])

    assert l3._exact_records(NS(records=EvilRecords([{"uuid": "real"}]))) == [
        {"uuid": "real"}]


@pytest.mark.asyncio
async def test_foreign_episode_is_not_an_l3_profile(monkeypatch):
    for record in (
        {"content": "owner fact", "created_at": "2026-01-01",
         "origin_class": "owner", "authoritative_fact": True,
         "provenance_id": "prov-1"},
        {"content": "no provenance", "created_at": "2026-01-01",
         "origin_class": "agent_derived", "authoritative_fact": False,
         "provenance_id": None},
        {"content": "truthy flag", "created_at": "2026-01-01",
         "origin_class": "agent_derived", "authoritative_fact": 0,
         "provenance_id": "prov-1"},
    ):
        out = await l3.get_l3_fractal_context(_getter(record, monkeypatch), "Atlas")
        assert "No L3 profile found" in out
        assert record["content"] not in out
    good = {"content": "профиль", "created_at": "2026-01-01", **TRUST}
    out = await l3.get_l3_fractal_context(_getter(good, monkeypatch), "Atlas")
    assert "профиль" in out


@pytest.mark.asyncio
async def test_mark_derived_requires_exact_echo(monkeypatch):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")
    for records in (
        [{"uuid": "other", "tainted_entities": 0}],
        [{"uuid": "e1", "tainted_entities": True}],
        [{"uuid": "e1", "tainted_entities": 0},
         {"uuid": "e1", "tainted_entities": 0}],
    ):
        gr = NS(driver=NS(execute_query=AsyncMock(return_value=NS(records=records))))
        with pytest.raises(RuntimeError, match="not attested"):
            await l3._mark_l3_derived_origin(gr, "e1")


@pytest.mark.asyncio
async def test_evil_datetime_and_hung_driver(monkeypatch):
    class EvilDT(datetime):
        def isoformat(self, *a, **k):
            return "X" * 1_000_000

    record = {"content": "p", "created_at": EvilDT(2026, 1, 1), **TRUST}
    out = await l3.get_l3_fractal_context(_getter(record, monkeypatch), "Atlas")
    assert "2026-01-01" in out and len(out) < 200

    monkeypatch.setattr(l3, "_DRIVER_TIMEOUT_SECONDS", 0.05)

    async def hang(query, **kwargs):
        await asyncio.sleep(3600)

    gr = NS(driver=NS(execute_query=hang))
    with pytest.raises(asyncio.TimeoutError):
        await l3.get_l3_fractal_context(gr, "Atlas")
