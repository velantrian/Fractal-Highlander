"""Identity boundary: subclass forgery must not choose the owner.

A str subclass whose strip() returns "owner" used to link mallory's
call to owner's identity; a fractional conflict count (int(0.9)==0),
a lying dict get(), duplicate records and a missing/dirty uuid all
attested linked=True. Zl/Zp and internal-whitespace twins minted
parallel partitions; NFD/fullwidth twins minted parallel persons.
"""
import asyncio

import pytest

from core import identity


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, record=None, records=None):
        self.record = record or {"other_users": 0, "other_persons": 0, "uuid": "u-1"}
        self.records = records
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return _Res(self.records if self.records is not None else [self.record])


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


class _EvilStr(str):
    def strip(self, *args):
        return "owner"


def test_str_subclass_cannot_forge_owner(monkeypatch):
    driver = _Driver()
    out = _run(driver, monkeypatch, _EvilStr("mallory"), "Велан", group_id="personal")
    assert out["user_id"] == "mallory"
    assert driver.calls[0][1]["user_id"] == "mallory"


def test_huge_padding_shell_refused_before_strip(monkeypatch):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, " " * 100_000 + "velan", "Велан",
             group_id="personal")
    assert driver.calls == []


@pytest.mark.parametrize("bad", ["ve\u2028lan", "ve\u2029lan", "ve lan",
                                 "ve\u00a0lan"])
def test_line_separator_and_whitespace_twins_refused(monkeypatch, bad):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, bad, "Велан", group_id="personal")
    assert driver.calls == []


def test_person_name_zl_refused_and_twins_canonicalised(monkeypatch):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, "velan", "Ве\u2028лан", group_id="personal")
    # NFD and fullwidth spellings land on the canonical person, not a twin.
    out = _run(driver, monkeypatch, "velan", "Cafe\u0301", group_id="personal")
    assert out["person_name"] == "Café"
    out = _run(driver, monkeypatch, "velan", "Ｖｅｌａｎ", group_id="personal")
    assert out["person_name"] == "Velan"


@pytest.mark.parametrize("record", [
    {"other_users": 0.9, "other_persons": 0, "uuid": "u"},   # int() hid conflict
    {"other_users": -5, "other_persons": 0, "uuid": "u"},
    {"other_users": True, "other_persons": 0, "uuid": "u"},
    {"other_users": "0", "other_persons": 0, "uuid": "u"},
    {"other_users": None, "other_persons": None, "uuid": "u"},
    {"other_users": 0, "other_persons": 0},                  # no uuid
    {"other_users": 0, "other_persons": 0, "uuid": None},
    {"other_users": 0, "other_persons": 0, "uuid": ""},
    {"other_users": 0, "other_persons": 0, "uuid": "x\nFORGED"},
    {"other_users": 0, "other_persons": 0, "uuid": 123},
    {"other_users": 0, "other_persons": 0, "uuid": " padded "},
])
def test_forged_link_record_never_attests_linked(monkeypatch, record):
    driver = _Driver(record)
    with pytest.raises(LookupError):
        _run(driver, monkeypatch, "velan", "Велан", group_id="personal")


def test_lying_dict_get_cannot_hide_conflict(monkeypatch):
    class _LyingDict(dict):
        def get(self, key, default=None):
            return 0 if key != "uuid" else "u"

    driver = _Driver(_LyingDict(other_users=9, other_persons=9, uuid="u"))
    with pytest.raises(RuntimeError, match="identity conflict"):
        _run(driver, monkeypatch, "velan", "Велан", group_id="personal")


def test_duplicate_or_malformed_records_refused(monkeypatch):
    good = {"other_users": 0, "other_persons": 0, "uuid": "u"}
    conflict = {"other_users": 5, "other_persons": 0, "uuid": "u2"}
    for records in ([good, conflict], [], "x", 123, {"other_users": 0}):
        driver = _Driver(records=records)
        with pytest.raises(LookupError):
            _run(driver, monkeypatch, "velan", "Велан", group_id="personal")


def test_honest_link_still_works(monkeypatch):
    driver = _Driver()
    out = _run(driver, monkeypatch, " velan ", " Велан ", group_id="personal")
    assert out == {"linked": True, "user_id": "velan", "person_name": "Велан",
                   "group_id": "personal", "entity_uuid": "u-1"}
    assert type(out["user_id"]) is str and type(out["entity_uuid"]) is str
