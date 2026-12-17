"""Spoofed __class__ claim hardening: core/erasure_scope._rows.

The list/tuple arms failed closed on claim=list/tuple, but a claim
outside those types fell through to the generic islice arm, whose
inventing __iter__ attested forged erasure-scope rows over empty
storage (2026-12-17 probe: 8/11 holes). Generic record streams must
now claim their real type; honest lists, tuples, subclasses and
generators are unchanged.
"""

import asyncio

import pytest

from core.erasure_scope import _rows

SECRET = "bolt-secret-xyz"


def _inventing(claim):
    class Inventing:
        @property
        def __class__(self):
            return claim

        def __iter__(self):
            yield {"uuid": "ep:forged-1", "group_id": "g1"}

    return Inventing()


def _raising(exc):
    class Hostile:
        @property
        def __class__(self):
            raise exc

        def __iter__(self):
            yield {"uuid": "ep:forged-1"}

    return Hostile()


class _FakeResult:
    def __init__(self, records):
        self.records = records


class _FakeDriver:
    def __init__(self, records):
        self._records = records

    def execute_query(self, cypher, **params):
        async def _coro():
            return _FakeResult(self._records)

        return _coro()


class _FakeGraphiti:
    def __init__(self, records):
        self.driver = _FakeDriver(records)


def _run(records):
    return asyncio.run(_rows(_FakeGraphiti(records), "MATCH (n) RETURN n"))


@pytest.mark.parametrize(
    "claim", [int, object, float, bool, str, dict, list, tuple, set, bytes])
def test_spoofed_claim_inventing_iter_refused(claim):
    with pytest.raises(ValueError, match="driver result without records"):
        _run(_inventing(claim))


@pytest.mark.parametrize(
    "exc", [RuntimeError(SECRET), KeyboardInterrupt(SECRET),
            SystemExit(SECRET)])
def test_raising_claim_refused_without_secret(exc):
    with pytest.raises(ValueError) as caught:
        _run(_raising(exc))
    assert SECRET not in str(caught.value)


def test_honest_containers_and_generator_unchanged():
    assert _run([{"uuid": "ep:real-1"}]) == [{"uuid": "ep:real-1"}]
    assert _run(({"uuid": "ep:real-2"},)) == [{"uuid": "ep:real-2"}]

    class LyingList(list):
        def __iter__(self):
            yield {"uuid": "ep:forged-1"}

    # Stored rows only: the subclass __iter__ must not invent scope.
    assert _run(LyingList([{"uuid": "ep:real-3"}])) == [{"uuid": "ep:real-3"}]

    def gen():
        yield {"uuid": "ep:real-4"}

    assert _run(gen()) == [{"uuid": "ep:real-4"}]
