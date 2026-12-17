"""Identity twins + conflict-write: refused link must not write.

VS/CGJ/enclosing marks and homoglyph words minted a parallel person;
a VS/fullwidth/homoglyph uuid attested a twin entity; a raising
driver-record getter leaked raw driver detail; and the Cypher MERGEd
User/Entity (stamping a uuid) before the conflict counts, so a
refused link still wrote orphans. No lock/timeout let concurrent
ensures both observe "no other user" and a hung driver hang forever.
"""
import asyncio
import time

import pytest

from core import identity


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, record=None):
        self.record = record or {"other_users": 0, "other_persons": 0,
                                  "uuid": "u-1"}
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return _Res([self.record])


def _install(monkeypatch, driver):
    class _G:
        pass

    graphiti = _G()
    graphiti.driver = driver

    class _Client:
        async def ensure_ready(self):
            return graphiti

    monkeypatch.setattr(identity, "get_graphiti_client", lambda: _Client())


def _run(driver, monkeypatch, *args, **kwargs):
    _install(monkeypatch, driver)
    return asyncio.run(identity.ensure_user_identity_entity(*args, **kwargs))


@pytest.mark.parametrize("name", [
    "Велан\ufe0f",          # variation selector twin
    "Велан\u034f",          # combining grapheme joiner
    "Велан\u20dd",          # enclosing mark
    "V\u0435lan",           # Cyrillic е inside a Latin word
    "Vel\u03bfn",           # Greek omicron inside a Latin word
])
def test_person_name_invisible_and_homoglyph_twins_refused(monkeypatch, name):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, "velan", name, group_id="personal")
    assert driver.calls == []


def test_honest_bilingual_name_still_links(monkeypatch):
    driver = _Driver()
    out = _run(driver, monkeypatch, "velan", "Велан Velan",
               group_id="personal")
    assert out["person_name"] == "Велан Velan" and out["linked"] is True


@pytest.mark.parametrize("bad_id", ["x]forged", "[velan", "vel\\an"])
def test_bracket_backslash_ids_refused(monkeypatch, bad_id):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, bad_id, "Велан", group_id="personal")
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, "velan", "Велан", group_id=bad_id)
    assert driver.calls == []


@pytest.mark.parametrize("uuid", ["u-1\ufe0f", "ｕ-1", "u-\u0430",
                                  "u-1\u0301"])
def test_twin_uuid_never_attests_linked(monkeypatch, uuid):
    driver = _Driver({"other_users": 0, "other_persons": 0, "uuid": uuid})
    with pytest.raises(LookupError):
        _run(driver, monkeypatch, "velan", "Велан", group_id="personal")


def test_raising_record_getter_fails_closed_without_leak(monkeypatch):
    class _Boom:
        def get(self, key):
            raise RuntimeError("SECRET-DB-DETAIL")

    driver = _Driver(_Boom())
    with pytest.raises(LookupError) as exc:
        _run(driver, monkeypatch, "velan", "Велан", group_id="personal")
    assert "SECRET" not in str(exc.value)


def test_raising_records_property_fails_closed_without_leak(monkeypatch):
    class _BoomRes:
        @property
        def records(self):
            raise RuntimeError("SECRET2")

    class _BoomDriver(_Driver):
        async def execute_query(self, cypher, **params):
            return _BoomRes()

    with pytest.raises(LookupError) as exc:
        _run(_BoomDriver(), monkeypatch, "velan", "Велан",
             group_id="personal")
    assert "SECRET" not in str(exc.value)


def test_conflict_counts_read_before_any_merge(monkeypatch):
    driver = _Driver()
    _run(driver, monkeypatch, "velan", "Велан", group_id="personal")
    cypher = driver.calls[0][0]
    # Counts first; every MERGE lives inside the no-conflict FOREACH,
    # so a refused link writes no orphan User/Entity and stamps no uuid.
    assert cypher.index("count(DISTINCT other)") < cypher.index("FOREACH")
    assert cypher.index("FOREACH") < cypher.index("MERGE (u:User")
    assert cypher.index("FOREACH") < cypher.index("MERGE (p:Entity")
    assert "matches <= 1 AND other_users = 0" in cypher


def test_conflict_without_uuid_is_conflict_not_lookup(monkeypatch):
    # Conditional write never ran: honest conflict shape has uuid null.
    driver = _Driver({"other_users": 1, "other_persons": 0, "uuid": None})
    with pytest.raises(RuntimeError, match="identity conflict"):
        _run(driver, monkeypatch, "velan", "Велан", group_id="personal")


def test_hung_driver_is_time_bounded(monkeypatch):
    class _HangDriver(_Driver):
        async def execute_query(self, cypher, **params):
            await asyncio.sleep(30)

    monkeypatch.setattr(identity, "_QUERY_TIMEOUT_SECONDS", 0.05)
    started = time.monotonic()
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        _run(_HangDriver(), monkeypatch, "velan", "Велан",
             group_id="personal")
    assert time.monotonic() - started < 2


def test_concurrent_ensures_are_serialised(monkeypatch):
    class _SlowDriver(_Driver):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0

        async def execute_query(self, cypher, **params):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.05)
            self.active -= 1
            return _Res([self.record])

    driver = _SlowDriver()
    _install(monkeypatch, driver)

    async def _both():
        return await asyncio.gather(
            identity.ensure_user_identity_entity(
                "velan", "Велан", group_id="personal"),
            identity.ensure_user_identity_entity(
                "mallory", "Велан", group_id="personal"),
        )

    outs = asyncio.run(_both())
    assert all(out["linked"] for out in outs)
    assert driver.max_active == 1
