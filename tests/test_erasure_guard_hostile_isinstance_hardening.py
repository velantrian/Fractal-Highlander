"""Hostile __class__ must fail closed, never escape verbatim.

2026-12-17 probe: alias/token text/candidate item+fields/group
expr/event mode/candidates with a __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit/custom BaseException
leaked the secret 32/32; a stateful __class__ flipping str->int
then escaped as TypeError from the plain rebuild (36/36 total).
Erasure is evidence: a forged classification must attest nothing.
"""
import asyncio

import pytest

from core import erasure_guard as eg

SECRET = "SECRET-LEAK-0724"
EXC = [RuntimeError, KeyboardInterrupt, SystemExit,
       type("CustomBoom", (BaseException,), {})]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


class _Flip:
    def __init__(self):
        self.n = 0

    @property
    def __class__(self):
        self.n += 1
        return str if self.n == 1 else int


@pytest.mark.parametrize("exc", EXC)
def test_hostile_alias_refused(exc):
    with pytest.raises(ValueError, match="invalid cypher alias"):
        eg.blocked_node(_hostile(exc))


@pytest.mark.parametrize("exc", EXC)
def test_hostile_token_text_hashes_nothing(exc):
    assert eg.token_hashes(_hostile(exc)) == []


@pytest.mark.parametrize("exc", EXC)
def test_hostile_candidate_never_admitted(exc):
    assert eg.candidate_key(_hostile(exc)) == ("", "", "")
    item = {"type": "episode", "uuid": _hostile(exc), "group_id": "g1"}
    assert eg.candidate_key(item) == ("", "", "")


@pytest.mark.parametrize("exc", EXC)
def test_hostile_group_expr_refused(exc):
    with pytest.raises(ValueError, match="invalid group expression"):
        eg.recall_group_hold(_hostile(exc))


@pytest.mark.parametrize("exc", EXC)
def test_hostile_event_mode_refused(exc):
    row = {"event_id": "e1", "event_revision": 1, "database_revision": 2,
           "event_mode": _hostile(exc), "event_status": "SCOPED"}
    with pytest.raises(RuntimeError, match="invalid erasure event"):
        eg._event_fields(row)


@pytest.mark.parametrize("exc", EXC)
def test_hostile_candidates_refused(exc):
    with pytest.raises(ValueError, match="candidates must be a list"):
        asyncio.run(eg.admit_search_candidates(None, _hostile(exc)))
    assert asyncio.run(
        eg.admit_search_candidates(None, [_hostile(exc)])) == set()


def test_stateful_flip_fails_closed():
    with pytest.raises(ValueError, match="invalid cypher alias"):
        eg.blocked_node(_Flip())
    assert eg.token_hashes(_Flip()) == []
    item = {"type": "episode", "uuid": _Flip(), "group_id": "g1"}
    assert eg.candidate_key(item) == ("", "", "")
    with pytest.raises(ValueError, match="invalid group expression"):
        eg.recall_group_hold(_Flip())


def test_honest_paths_unchanged():
    assert eg.blocked_node("c")
    assert eg.token_hashes("distinctive secret token xyzzy")
    assert eg.candidate_key(
        {"type": "episode", "uuid": "u1", "group_id": "g1"}
    ) == ("episode", "u1", "g1")
    assert eg.recall_group_hold("c.group_id")
