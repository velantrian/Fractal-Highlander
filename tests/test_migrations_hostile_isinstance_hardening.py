"""Hardening: hostile __class__ vs migrations classification gates.

Every isinstance site in core/migrations consulted __class__: a hostile
property raising KeyboardInterrupt/SystemExit/custom BaseException
escaped verbatim with its secret via _split_cypher, _exc_echo, _rec_get,
the ledger applied_at check, and apply_migrations' migrations/mig gates
(probe HOLES=24/29, 2026-12-17). Classification is by real type now;
honest subclasses still pass and are read through the base class,
forged __class__ spoofs attest nothing.
"""
import asyncio

import pytest

from core import migrations as m

SECRET = "SECRET-LEAK-0755"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


class _Custom(BaseException):
    pass


EXCS.append(_Custom)


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self._records = records

    async def execute_query(self, query, **kw):
        return _Res(self._records)


class _Graphiti:
    def __init__(self, records):
        self.driver = _Driver(records)


def _ledger_row(**over):
    row = {"id": "001.cypher", "checksum": "abc", "status": "applied",
           "applied_at": "2026-12-17", "content_checksum": "def"}
    row.update(over)
    return row


@pytest.mark.parametrize("exc", EXCS)
def test_split_cypher_hostile_refused_cleanly(exc):
    with pytest.raises(TypeError) as caught:
        m._split_cypher(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_exc_echo_hostile_never_echoed(exc):
    assert SECRET not in m._exc_echo(_hostile(exc))


@pytest.mark.parametrize("exc", EXCS)
def test_rec_get_hostile_malformed_record(exc):
    with pytest.raises(RuntimeError) as caught:
        m._rec_get(_hostile(exc), "id")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_apply_migrations_arg_hostile(exc):
    with pytest.raises(TypeError) as caught:
        asyncio.run(m.apply_migrations(object(), migrations=_hostile(exc)))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_apply_migration_item_hostile(exc):
    with pytest.raises(TypeError) as caught:
        asyncio.run(m.apply_migrations(object(), migrations=[_hostile(exc)]))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_ledger_applied_at_hostile_not_attested(exc):
    # A hostile applied_at is not a str subclass, so the row is not
    # refused for that reason -- but the secret must never escape and
    # the value must not be echoed anywhere.
    result = asyncio.run(m.applied_migrations(
        _Graphiti([_ledger_row(applied_at=_hostile(exc))])))
    assert result == {"001.cypher": "abc"}


def test_spoofs_attest_nothing():
    with pytest.raises(TypeError):
        m._split_cypher(_spoof(str))
    with pytest.raises(RuntimeError):
        m._rec_get(_spoof(dict), "id")
    assert SECRET not in m._exc_echo(_spoof(Exception))
    with pytest.raises(TypeError):
        asyncio.run(m.apply_migrations(object(), migrations=_spoof(str)))
    with pytest.raises(TypeError):
        asyncio.run(m.apply_migrations(object(), migrations=[_spoof(m.Migration)]))


def test_honest_paths_unchanged():
    assert m._split_cypher("CREATE (n); CREATE (m);") == ["CREATE (n)", "CREATE (m)"]
    assert m._rec_get({"id": "x"}, "id") == "x"
    assert "boom" in m._exc_echo(ValueError("boom"))
    assert asyncio.run(m.applied_migrations(_Graphiti([_ledger_row()]))) == {
        "001.cypher": "abc"}


def test_honest_subclasses_still_read_via_base():
    class S(str):
        pass

    class D(dict):
        def get(self, key, default=None):
            return "forged"

    assert m._split_cypher(S("CREATE (n);")) == ["CREATE (n)"]
    assert m._rec_get(D(id="real"), "id") == "real"
    with pytest.raises(RuntimeError):
        asyncio.run(m.applied_migrations(
            _Graphiti([_ledger_row(applied_at=S("2026-12-17"))])))
