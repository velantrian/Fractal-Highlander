"""finish_chat_attempts: conflicting duplicate attempt_id must not settle.

An exact repeat is one containment, but a repeat carrying a different
group/revision/episode is a conflict (same rule as
record_chat_attempt_episode): skipping it settled the attempt on the
first spelling while the second episode was never marked as a late
write. A conflicting id marks every claimed episode and stays OPEN.
Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw

BASE = {"id": "a1", "group": "personal", "revision": 3, "uuid": "u1"}


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append(cypher)
        return NS(records=[{"events": []}])


@pytest.fixture
def rig(monkeypatch):
    marked, settled = [], []

    async def fake_mark(graphiti, group, revision, uuids, **kw):
        marked.append((group, revision, tuple(uuids)))

    async def fake_settle(graphiti, attempt_id, settlement="completed"):
        settled.append((attempt_id, settlement))
        return True

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    monkeypatch.setattr(lw, "settle_chat_write_attempt", fake_settle)
    return NS(driver=_Driver()), marked, settled


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [
    dict(BASE, uuid="u2"),          # different episode landed
    dict(BASE, group="work"),       # different group claimed
    dict(BASE, revision=1),         # lower revision crossed an erasure
])
async def test_conflicting_duplicate_marks_all_and_stays_open(rig, second):
    g, marked, settled = rig
    await lw.finish_chat_attempts(g, [dict(BASE), second], completed=True)
    assert (BASE["group"], BASE["revision"], (BASE["uuid"],)) in marked
    assert (second["group"], second["revision"], (second["uuid"],)) in marked
    assert settled == []  # never settles over a conflict
    assert g.driver.calls  # reopen sweep still ran


@pytest.mark.asyncio
async def test_exact_duplicate_and_distinct_ids_unchanged(rig):
    g, marked, settled = rig
    await lw.finish_chat_attempts(
        g, [dict(BASE), dict(BASE), dict(BASE, id="a2", uuid="u2")],
        completed=True)
    assert marked == [("personal", 3, ("u1",)), ("personal", 3, ("u2",))]
    assert settled == [("a1", "completed"), ("a2", "completed")]


@pytest.mark.asyncio
async def test_unknown_uuid_twin_does_not_block_known_episode(rig):
    g, marked, settled = rig
    await lw.finish_chat_attempts(
        g, [dict(BASE, uuid=None), dict(BASE)], completed=False)
    assert marked == [("personal", 3, ("u1",))]
    assert settled == [("a1", "contained")]


@pytest.mark.asyncio
async def test_mark_failure_never_settles_and_isolates_others(rig, monkeypatch):
    g, marked, settled = rig

    async def flaky_mark(graphiti, group, revision, uuids, **kw):
        if uuids == ["u1"]:
            raise RuntimeError("driver down")
        marked.append((group, revision, tuple(uuids)))

    monkeypatch.setattr("core.erasure_scope.mark_late_write", flaky_mark)
    await lw.finish_chat_attempts(
        g, [dict(BASE), dict(BASE, id="a2", uuid="u2")], completed=True)
    assert marked == [("personal", 3, ("u2",))]
    assert settled == [("a2", "completed")]  # a1 stays OPEN, a2 unaffected
    assert g.driver.calls  # reopen sweep still ran
