"""Late-write fence, second pass: twin identities and false attestation.

The id policy here must match erasure_scope._inert_id, or a VS/fullwidth/
homoglyph twin group slips past the real group's hold at begin time and
then strands containment. A single returned row must name the attempt it
attests, duplicated rows are one containment, and malformed driver output
fails loudly instead of reporting "nothing held". Invented values only.
"""
import asyncio
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw
from core.erasure_guard import ErasureFenceChanged


class _Driver:
    def __init__(self, seq=None):
        self.calls = []
        self.seq = list(seq) if seq is not None else [[{"id": "a1"}]]

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return NS(records=self.seq.pop(0) if self.seq else [])


def _g(seq=None):
    return NS(driver=_Driver(seq))


@pytest.mark.parametrize("bad", [
    "personal\ufe0f",        # variation selector twin
    "personal\u034f",        # combining grapheme joiner
    "p\u0435rsonal",         # Cyrillic homoglyph in a Latin word
    "\uff50ersonal",         # fullwidth twin (NFKC-unstable)
    "personal\u20e3",        # enclosing keycap mark
    "cafe\u0301",            # NFD combining form
])
def test_require_id_refuses_twins_like_erasure_scope(bad):
    with pytest.raises(ValueError):
        lw._require_id(bad, "group_id")
    assert lw._require_id("personal", "group_id") == "personal"


def test_require_id_refuses_str_subclass():
    class EvilStr(str):
        pass

    with pytest.raises(ValueError):
        lw._require_id(EvilStr("personal"), "group_id")


@pytest.mark.asyncio
async def test_begin_refuses_twin_group_and_lying_types_before_query(monkeypatch):
    async def noop(graphiti):
        pass

    monkeypatch.setattr(lw, "ensure_erasure_constraints", noop)

    class EvilInt(int):
        def __le__(self, other):
            return True

        def __ge__(self, other):
            return True

    class EvilSha(str):
        def __len__(self):
            return 64

    g = _g()
    for kwargs in (
        dict(group_id="personal\ufe0f", expected_revision=0, persist_id="p1"),
        dict(group_id="personal", expected_revision=EvilInt(10**30), persist_id="p1"),
        dict(group_id="personal", expected_revision=0, persist_id="p1",
             body_sha256=EvilSha("a" * 200)),
    ):
        with pytest.raises(ValueError):
            await lw.begin_chat_write_attempt(g, **kwargs)
    assert g.driver.calls == []


@pytest.mark.asyncio
async def test_begin_row_must_name_this_attempt(monkeypatch):
    async def noop(graphiti):
        pass

    monkeypatch.setattr(lw, "ensure_erasure_constraints", noop)
    with pytest.raises(ErasureFenceChanged):
        await lw.begin_chat_write_attempt(
            _g([[{"id": "someone-else"}]]),
            group_id="personal", expected_revision=0, persist_id="p1")


@pytest.mark.asyncio
async def test_record_and_settle_do_not_attest_wrong_row():
    assert await lw.record_chat_attempt_episode(
        _g([[{"id": "other"}]]), "a1", "u1") is False
    assert await lw.settle_chat_write_attempt(
        _g([[{"id": "other"}]]), "a1") is False
    assert await lw.record_chat_attempt_episode(
        _g([[{"id": "a1"}]]), "a1", "u1") is True
    assert await lw.settle_chat_write_attempt(
        _g([[{"id": "a1"}]]), "a1") is True


@pytest.mark.asyncio
async def test_reopen_events_exact_deduped_and_malformed_is_loud():
    g = _g([[{"events": ["ev1", "ev1", "ev2"]}]])
    assert await lw.reopen_for_unsettled_writes(g) == ["ev1", "ev2"]
    for events in ([""], ["ev\ufe0f"], "ev1", None, [123]):
        with pytest.raises(ValueError):
            await lw.reopen_for_unsettled_writes(_g([[{"events": events}]]))
    with pytest.raises(ValueError):
        await lw.reopen_for_unsettled_writes(_g([[]]))


@pytest.mark.asyncio
async def test_contain_duplicates_and_unlanded_update_not_counted(monkeypatch):
    marked = []

    async def fake_mark(graphiti, group, revision, uuids, any_group=False,
                        ingest_claim_key=None):
        marked.append(uuids[0])

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    claim = {"k": "k1", "g": "personal", "r": 1, "u": "u1"}
    # Same claim twice, settlement update matches nothing: counted zero.
    seq = [[claim, dict(claim)], [], []]
    out = await lw.contain_known_unsettled_writes(_g(seq))
    assert marked == ["u1"]
    assert out == {"contained": 0}
    # Landed update: counted once even with the duplicate row.
    seq = [[claim, dict(claim)], [{"k": "k1"}], []]
    out = await lw.contain_known_unsettled_writes(_g(seq))
    assert out == {"contained": 1}


@pytest.mark.asyncio
async def test_finish_refuses_endless_list_subclass_and_dedupes(monkeypatch):
    settled = []

    async def spy(graphiti, attempt_id, settlement="completed"):
        settled.append(attempt_id)
        return True

    monkeypatch.setattr(lw, "settle_chat_write_attempt", spy)

    async def fake_mark(*a, **k):
        return None

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)

    class Endless(list):
        def __iter__(self):
            while True:
                yield {"id": "a1", "group": "personal", "revision": 1, "uuid": "u1"}

    g = _g([[{"events": []}]])
    await asyncio.wait_for(
        lw.finish_chat_attempts(g, Endless([1]), completed=True), timeout=5)
    assert settled == []  # refused whole; reopen sweep still ran
    entry = {"id": "a1", "group": "personal", "revision": 1, "uuid": "u1"}
    await lw.finish_chat_attempts(
        _g([[{"events": []}]]), [entry, dict(entry)], completed=True)
    assert settled == ["a1"]


@pytest.mark.asyncio
async def test_list_unsettled_validates_rows():
    good = {"kind": "ingest", "key": "k1", "group_id": "personal",
            "state": "OPEN", "episode_uuid": None, "attempted_at": None,
            "events": ["ev1", "ev1"]}
    out = await lw.list_unsettled_writes(_g([[good], []]))
    assert out[0]["events"] == ["ev1"]
    for dirty in (dict(good, key=""), dict(good, group_id="personal\ufe0f"),
                  dict(good, events="ev1"), dict(good, kind="other")):
        with pytest.raises(ValueError):
            await lw.list_unsettled_writes(_g([[dirty], []]))


@pytest.mark.asyncio
async def test_rows_malformed_container_and_record_fail_clean():
    class D:
        def __init__(self, records):
            self.records = records

        async def execute_query(self, cypher, **params):
            return NS(records=self.records)

    for records in ({"id": "a1"}, "a1", None, [{"id": "a1"}, "junk"],
                    [[("id", "a1")]]):
        with pytest.raises(ValueError, match="malformed driver"):
            await lw._rows(NS(driver=D(records)), "MATCH ...")
    assert await lw._rows(NS(driver=D([{"id": "a1"}])), "MATCH ...") == [{"id": "a1"}]
