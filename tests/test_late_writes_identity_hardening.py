"""Late-write fence identity: look-alike ids must not fail open.

A padded / zero-width / bidi group_id records the attempt under a group no
erasure matches, so the real group never pauses. Exact ids only, bounded
scans, per-row containment isolation. Invented values, fake driver.
"""
import asyncio
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw
from core.authorship import _clean_id as author_id


class _Driver:
    def __init__(self, records=None):
        self.calls = []
        self.records = records if records is not None else [{"id": "a1"}]

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return NS(records=list(self.records))


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


@pytest.mark.parametrize("bad", [" g", "g ", "g\u200b", "g\u202e", "a b", "a\nb",
                                 "a\u2028b", "x" * 513, "", 123, None])
def test_require_id_exact(bad):
    with pytest.raises(ValueError):
        lw._require_id(bad, "group_id")
    assert lw._require_id("personal", "group_id") == "personal"


@pytest.mark.asyncio
async def test_begin_refuses_lookalike_group_before_any_query():
    g = _G()
    for group in (" personal", "personal\u200b"):
        with pytest.raises(ValueError):
            await lw.begin_chat_write_attempt(
                g, group_id=group, expected_revision=0, persist_id="p1")
    with pytest.raises(ValueError):
        await lw.begin_chat_write_attempt(
            g, group_id="personal", expected_revision=10**13, persist_id="p1")
    assert g.driver.calls == []


@pytest.mark.asyncio
async def test_settle_unhashable_vocabulary_is_value_error():
    with pytest.raises(ValueError):
        await lw.settle_chat_write_attempt(_G(), "a1", settlement=["completed"])


@pytest.mark.asyncio
async def test_rows_bounded_consumption():
    def endless():
        while True:
            yield {"id": "x"}

    class D:
        async def execute_query(self, cypher, **params):
            return NS(records=endless())

    g = NS(driver=D())
    rows = await lw._rows(g, "MATCH ...")
    assert len(rows) == lw._MAX_ROWS


@pytest.mark.asyncio
async def test_contain_dirty_row_does_not_strand_later_rows(monkeypatch):
    marked = []

    async def fake_mark(graphiti, group, revision, uuids, any_group=False,
                        ingest_claim_key=None):
        marked.append(uuids[0])

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    seq = [
        [{"k": "bad key", "g": "personal", "r": 1, "u": "u-bad"},
         {"k": "k2", "g": "personal", "r": 1, "u": "u2"}],          # claims
        [{"k": "k2"}],                                               # claim update landed
        [{"id": "a1", "g": "personal", "r": 1, "u": "u3"}],          # chats
        [{"id": "a1"}],                                              # settle
    ]

    class D:
        def __init__(self):
            self.calls = []

        async def execute_query(self, cypher, **params):
            self.calls.append(cypher)
            return NS(records=seq.pop(0) if seq else [])

    out = await lw.contain_known_unsettled_writes(NS(driver=D()))
    assert marked == ["u2", "u3"]
    assert out == {"contained": 2}


@pytest.mark.asyncio
async def test_finish_non_list_and_truthy_completed(monkeypatch):
    settled = []
    orig = lw.settle_chat_write_attempt

    async def spy(graphiti, attempt_id, settlement="completed"):
        settled.append(settlement)
        return True

    monkeypatch.setattr(lw, "settle_chat_write_attempt", spy)

    async def fake_mark(*a, **k):
        return None

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    g = _G(records=[{"events": []}])
    await lw.finish_chat_attempts(g, "abc", completed=True)  # no per-char spam
    assert settled == []
    await lw.finish_chat_attempts(
        g, [{"id": "a1", "group": "personal", "revision": 1, "uuid": "u1"}],
        completed="yes")  # truthy is not True: contained, never completed
    assert settled == ["contained"]


def test_authorship_rejects_line_separators():
    with pytest.raises(ValueError):
        author_id("a\u2028b", "user_id")
    assert author_id(" owner ", "user_id") == "owner"  # documented strip kept
