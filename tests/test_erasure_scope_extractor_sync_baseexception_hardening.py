"""Rebuild extractor sync surface: a raising extractor holds its edges.

Probed 2026-12-17: ``bounded_await(extractor(ep))`` evaluated the sync
call inside ``except Exception``, so a sync KeyboardInterrupt /
SystemExit / custom BaseException (or forged sync CancelledError)
escaped verbatim with its message and crashed the whole rebuild
instead of holding the edge. bounded_await only converts BaseException
inside the awaitable. The sync call is now evaluated separately; no
await point exists during it, so none of these can be genuine outer
cancellation. Genuine outer cancellation during the await still
propagates (bounded_await converts extractor self-cancellation to
RuntimeError, which holds).
"""
import asyncio

import pytest

from core import erasure_scope as es
from tests.test_erasure_scope_bounds_hardening import _rebuild_graph

SECRET = "SECRET-EXTRACTOR-7f3"
EDGES = [{"uuid": "edge1", "g": "grp", "fact": "A is B.", "name": "IS",
          "episodes": ["ep1"], "s": "ent1", "t": "ent2"}]


class Boom(BaseException):
    pass


def _rebuild(extractor):
    return asyncio.run(es.rebuild_area(
        _rebuild_graph(EDGES, [], live=["ep1"]), "ev1", extractor=extractor))


@pytest.mark.parametrize("exc", [
    KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
    asyncio.CancelledError(SECRET), TimeoutError(SECRET),
    RuntimeError(SECRET),
])
def test_sync_raising_extractor_holds_edge(exc):
    def extractor(ep):
        raise exc

    out = _rebuild(extractor)
    assert out["held_unmatched_edges"] == 1
    assert out["re_extracted_edges"] == 0
    assert SECRET not in repr(out)


def test_async_baseexception_extractor_holds_edge():
    async def extractor(ep):
        raise Boom(SECRET)

    out = _rebuild(extractor)
    assert out["held_unmatched_edges"] == 1 and out["re_extracted_edges"] == 0


def test_sync_non_awaitable_return_holds_edge():
    out = _rebuild(lambda ep: 123)
    assert out["held_unmatched_edges"] == 1 and out["re_extracted_edges"] == 0


def test_hostile_callable_class_holds_edge():
    class Meta(type):
        @property
        def __call__(cls):
            raise Boom(SECRET)

    class Hostile(metaclass=Meta):
        pass

    out = _rebuild(Hostile)
    assert out["held_unmatched_edges"] == 1 and out["re_extracted_edges"] == 0
    assert SECRET not in repr(out)


def test_non_callable_extractor_still_clean_type_error():
    with pytest.raises(TypeError, match="extractor must be callable"):
        _rebuild(123)


def test_honest_extractor_still_reopens():
    async def extractor(ep):
        return [{"source": "ent1", "target": "ent2", "fact": "A is B.",
                 "name": "IS", "input_sha256": "abc"}]

    out = _rebuild(extractor)
    assert out["re_extracted_edges"] == 1 and out["held_unmatched_edges"] == 0


def test_extractor_self_cancellation_holds_not_propagates():
    async def extractor(ep):
        raise asyncio.CancelledError(SECRET)

    out = _rebuild(extractor)
    assert out["held_unmatched_edges"] == 1 and out["re_extracted_edges"] == 0


def test_genuine_outer_cancellation_propagates():
    async def extractor(ep):
        await asyncio.sleep(10)
        return []

    async def scenario():
        task = asyncio.ensure_future(es.rebuild_area(
            _rebuild_graph(EDGES, [], live=["ep1"]), "ev1", extractor=extractor))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
