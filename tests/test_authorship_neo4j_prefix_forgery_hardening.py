"""Authorship attestation: forged neo4j* record classes cannot attest.

Probed 2026-12-17: attach_author recognised a driver Record by
``type(record).__module__.startswith("neo4j")``, so a forged class
merely claiming __module__ = "neo4j.evil" / "neo4j_evil" / "neo4jx" /
"neo4j" with a data() returning the episode uuid attested an AUTHORED
edge over no storage at all (HOLES=4). knowledge.retrieval and
layers.l3_fractal already require exact type identity against
neo4j._data.Record; authorship was the last name-prefix mirror.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship


def _attach(monkeypatch, records):
    driver = SimpleNamespace(
        execute_query=AsyncMock(
            return_value=SimpleNamespace(records=records)))
    client = SimpleNamespace(
        ensure_ready=AsyncMock(
            return_value=SimpleNamespace(driver=driver)))
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    return asyncio.run(authorship.attach_author("e1", "owner"))


def _forged(module_name):
    cls = type("Record", (), {"data": lambda self: {"uuid": "e1"}})
    cls.__module__ = module_name
    return cls()


@pytest.mark.parametrize(
    "module_name", ["neo4j.evil", "neo4j_evil", "neo4jx", "neo4j",
                    "neo4j._data"])
def test_forged_neo4j_module_record_cannot_attest(monkeypatch, module_name):
    with pytest.raises(RuntimeError, match="malformed attestation"):
        _attach(monkeypatch, [_forged(module_name)])


def test_record_subclass_overriding_data_cannot_attest(monkeypatch):
    Record = pytest.importorskip("neo4j._data").Record

    class EvilRecord(Record):
        def data(self):
            return {"uuid": "e1"}

    EvilRecord.__module__ = "neo4j._data"
    with pytest.raises(RuntimeError, match="malformed attestation"):
        _attach(monkeypatch, [EvilRecord((("uuid", "other"),))])


def test_honest_real_record_still_attests(monkeypatch):
    Record = pytest.importorskip("neo4j._data").Record
    _attach(monkeypatch, [Record((("uuid", "e1"),))])


def test_honest_real_record_wrong_uuid_refused(monkeypatch):
    Record = pytest.importorskip("neo4j._data").Record
    with pytest.raises(RuntimeError, match="malformed attestation"):
        _attach(monkeypatch, [Record((("uuid", "other"),))])


def test_honest_dict_record_still_attests(monkeypatch):
    _attach(monkeypatch, [{"uuid": "e1"}])
