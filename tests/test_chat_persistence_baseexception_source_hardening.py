"""Chat persistence BaseException source mirror (2026-12-17 probe).

Sync driver evaluation (graphiti.driver / execute_query property /
sync raise), result.records, the record stream and row.get() were
caught only by except Exception, so hostile KeyboardInterrupt /
SystemExit / custom BaseException escaped verbatim with its secret
message; a forged sync CancelledError masqueraded as outer
cancellation though no query was attempted. bounded_await only
converts BaseException inside the awaitable. Fake driver only.
"""
import asyncio

import pytest

from core import chat_persistence as cp

SECRET = "SECRET-LEAK-0525"


class _Boom(BaseException):
    pass


class _Res:
    def __init__(self, records):
        self.records = records


class _Seq:
    def __init__(self, results):
        self.results = list(results)
        self.driver = self

    async def execute_query(self, query, **params):
        return self.results.pop(0)


class _HostileRow:
    def get(self, key):
        raise SystemExit(SECRET)


class _HostileStream:
    def __iter__(self):
        return self

    def __next__(self):
        raise _Boom(SECRET)


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET),
                                 SystemExit(SECRET), _Boom(SECRET),
                                 asyncio.CancelledError(SECRET)])
def test_sync_driver_raise_is_clean_runtime_error(exc):
    class _G:
        class driver:
            @staticmethod
            def execute_query(query, **params):
                raise exc
    with pytest.raises(RuntimeError, match="graph query failed") as ei:
        run(cp._execute(_G(), "q"))
    assert SECRET not in str(ei.value)


def test_hostile_driver_property_is_clean():
    class _G:
        @property
        def driver(self):
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(RuntimeError, match="graph query failed"):
        run(cp._execute(_G(), "q"))


def test_hostile_execute_query_property_is_clean():
    class _D:
        @property
        def execute_query(self):
            raise SystemExit(SECRET)

    class _G:
        driver = _D()
    with pytest.raises(RuntimeError, match="graph query failed"):
        run(cp._execute(_G(), "q"))


def test_hostile_records_property_is_clean():
    class _R:
        @property
        def records(self):
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(RuntimeError, match="unreadable records"):
        cp._records(_R(), 1)


def test_hostile_record_stream_is_clean():
    with pytest.raises(RuntimeError, match="unreadable records"):
        cp._records(_Res(_HostileStream()), 1)


def test_allocate_hostile_row_get_is_clean():
    g = _Seq([_Res([]), _Res([]), _Res([_HostileRow()])])
    with pytest.raises(RuntimeError, match="unreadable record") as ei:
        run(cp.allocate_turn_index(g, "owner", "conv1"))
    assert SECRET not in str(ei.value)


def test_count_hostile_row_get_is_clean():
    g = _Seq([_Res([_HostileRow()])])
    with pytest.raises(RuntimeError, match="unreadable record"):
        run(cp.get_conversation_turn_count(g, "owner", "conv1"))


def test_mark_hostile_row_get_is_clean():
    g = _Seq([_Res([_HostileRow()])])
    with pytest.raises(RuntimeError, match="unreadable record"):
        run(cp.mark_turns_summarized(
            g, turn_uuids=["t1"], summary_uuid="s1"))


def test_window_hostile_stream_is_incomplete_not_fatal():
    g = _Seq([_Res(_HostileStream())])
    turns = run(cp.fetch_persisted_turn_window(
        g, user_id="owner", conversation_id="conv1",
        end_turn_index=1, window_size=1, wait_timeout=0))
    assert turns == []


def test_window_hostile_row_is_dropped():
    g = _Seq([_Res([_HostileRow()])])
    turns = run(cp.fetch_persisted_turn_window(
        g, user_id="owner", conversation_id="conv1",
        end_turn_index=1, window_size=1, wait_timeout=0))
    assert turns == []


def test_genuine_outer_cancellation_still_propagates():
    class _G:
        class driver:
            @staticmethod
            async def execute_query(query, **params):
                await asyncio.sleep(60)

    async def main():
        task = asyncio.ensure_future(cp._execute(_G(), "q"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    run(main())


def test_honest_controls_unchanged():
    g = _Seq([_Res([]), _Res([]), _Res([{"turn_index": 3}])])
    assert run(cp.allocate_turn_index(g, "owner", "conv1")) == 3
    g = _Seq([_Res([{"uuid": "u1", "content": "hi", "turn_index": 1}])])
    assert run(cp.fetch_persisted_turn_window(
        g, user_id="owner", conversation_id="conv1",
        end_turn_index=1, window_size=1, wait_timeout=0)) == [
        {"uuid": "u1", "content": "hi", "turn_index": 1}]
