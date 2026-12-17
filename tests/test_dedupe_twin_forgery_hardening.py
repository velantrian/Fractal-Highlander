"""queries/dedupe: twin identities must not create or hide duplicates."""
import asyncio

import pytest

from queries.dedupe import (
    duplicate_groups,
    fetch_episodes,
    mark_duplicate,
    purge_deleted,
    set_fingerprint,
)


def row(uid="u1", group="personal", text="hello world"):
    return {"uuid": uid, "group_id": group, "text": text}


def test_case_invisible_homoglyph_uid_twins_are_one_episode():
    assert duplicate_groups([row("U1"), row("u1")]) == []
    assert duplicate_groups([row("u1"), row("u\u200b1")]) == []
    assert duplicate_groups([row("a1"), row("\u04301")]) == []  # Cyrillic а


def test_group_twins_do_not_hide_duplicates():
    groups = duplicate_groups([row("u1", "ｐersonal"), row("u2", "personal")])
    assert len(groups) == 1 and len(groups[0]) == 2
    # Invisible/mixed-script group is refused, not a parallel namespace.
    assert duplicate_groups([row("u1", "perso\u200bnal"), row("u2", "personal")]) == []
    # Case still separates namespaces (no cross-boundary merge).
    assert duplicate_groups([row("u1", "Personal"), row("u2", "personal")]) == []


def test_unknown_group_twins_stay_excluded():
    assert duplicate_groups([row("u1", "ｕnknown"), row("u2", "ｕnknown")]) == []
    assert duplicate_groups([row("u1", "unk\u200bnown"), row("u2", "unk\u200bnown")]) == []


class LyingStr(str):
    def strip(self, *a):
        return "clean-id"

    def casefold(self):
        return "personal"


class EvilDict(dict):
    def get(self, k, d=None):
        return {"uuid": "forged", "group_id": "personal", "text": "hello world"}[k]


def test_subclass_forgery_does_not_group():
    groups = duplicate_groups([row(LyingStr("evil")), row("u2")])
    assert [[r["uuid"] for r in g] for g in groups] == [["evil", "u2"]]
    evil = EvilDict(uuid="real", group_id="other", text="different")
    assert duplicate_groups([evil, row("u2")]) == []


def test_bounded_scan_and_huge_text():
    def endless():
        i = 0
        while True:
            yield row(f"u{i}", text=f"t{i}")
            i += 1

    assert duplicate_groups(endless()) == []  # capped, terminates
    assert duplicate_groups([row("u1", text="x " * 600_000), row("u2", text="x " * 600_000)]) == []


class FakeDriver:
    def __init__(self, records):
        self.records = records
        self.calls = []

    async def execute_query(self, query, **kw):
        self.calls.append((query, kw))
        return type("R", (), {"records": self.records})()


def test_purge_days_bounds_and_count_attestation():
    for bad in (0, -1, True, 10**12, "30"):
        with pytest.raises(ValueError):
            asyncio.run(purge_deleted(FakeDriver([]), bad))
    for forged in (True, -5, "3", 10**13):
        with pytest.raises(RuntimeError):
            asyncio.run(purge_deleted(FakeDriver([{"purged": forged}]), 30, group_id="personal"))
    assert asyncio.run(purge_deleted(FakeDriver([{"purged": 3}]), 30, group_id="personal")) == 3
    assert asyncio.run(purge_deleted(FakeDriver([]), 30, group_id="personal")) == 0


def test_mark_duplicate_refuses_self_and_dirty_ids():
    driver = FakeDriver([{"updated": 1}])
    with pytest.raises(ValueError):
        asyncio.run(mark_duplicate(driver, "U1", "u1"))
    with pytest.raises(ValueError):
        asyncio.run(mark_duplicate(driver, "u\u200b1", "u2"))
    asyncio.run(mark_duplicate(driver, " u1 ", "u2", group_id="personal"))
    assert driver.calls[0][1]["uuid"] == "u1"


def test_set_fingerprint_validates():
    driver = FakeDriver([{"updated": 1}])
    with pytest.raises(ValueError):
        asyncio.run(set_fingerprint(driver, "u1", "not-a-hash"))
    asyncio.run(set_fingerprint(driver, "u1", "a" * 64, group_id="personal"))
    assert driver.calls[0][1] == {"uuid": "u1", "group_id": "personal", "fp": "a" * 64}


def test_fetch_episodes_isolates_malformed_records():
    class Boom:
        def __getitem__(self, k):
            raise RuntimeError("forged")

    driver = FakeDriver([Boom(), {"uuid": "u1", "text": "hi", "group_id": "personal"}])
    episodes = asyncio.run(fetch_episodes(driver))
    assert [e["uuid"] for e in episodes] == ["u1"]
