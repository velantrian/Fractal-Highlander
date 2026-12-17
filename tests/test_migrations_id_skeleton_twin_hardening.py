"""Visual-twin migration ids (probed 2026-12-16).

casefold alone let l1.cypher/I1.cypher, ace/all-Cyrillic асе,
log1/logl attest as two migrations and two ledger rows, so a renamed
twin file re-ran statements the ledger already attested. Same
skeleton registries as Observer/access_gate/config/gateway.
"""
import asyncio

import pytest

from core.migrations import Migration, _ledger, apply_migrations

TWIN_PAIRS = [
    ("l1.cypher", "I1.cypher"), ("O0.cypher", "00.cypher"),
    ("log1.cypher", "logl.cypher"), ("data_o.cypher", "data_0.cypher"),
    ("ace", "асе"), ("e1", "е1"), ("Ox", "Ох"),
    ("B1", "В1"), ("H1", "Н1"), ("T1", "Т1"),
    ("H1", "Η1"), ("M1", "Μ1"), ("N1", "Ν1"), ("Z1", "Ζ1"),
    ("001.cypher", "001.CYPHER"),
]


def _mig(mid):
    return Migration(migration_id=mid, checksum="abc123",
                     statements=("RETURN 1",))


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_list_visual_twins_refused(a, b):
    migs = sorted([_mig(a), _mig(b)], key=lambda m: m.migration_id)
    with pytest.raises(ValueError, match="duplicate migration_id"):
        asyncio.run(apply_migrations(None, migrations=migs))


class _Res:
    def __init__(self, recs):
        self.records = recs


class _Driver:
    def __init__(self, recs):
        self.recs = recs

    async def execute_query(self, query, **kw):
        return _Res(self.recs)


class _Graphiti:
    def __init__(self, recs):
        self.driver = _Driver(recs)


def _row(mid):
    return {"id": mid, "checksum": "abc123", "status": "applied",
            "applied_at": None, "content_checksum": None}


@pytest.mark.parametrize("a,b", TWIN_PAIRS[:5] + TWIN_PAIRS[-1:])
def test_ledger_visual_twin_rows_refused(a, b):
    with pytest.raises(RuntimeError, match="duplicate migration ledger"):
        asyncio.run(_ledger(_Graphiti([_row(a), _row(b)])))


def test_singleton_and_distinct_stay_valid():
    led = asyncio.run(_ledger(_Graphiti([_row("l1.cypher"),
                                         _row("s5.cypher"),
                                         _row("55.cypher")])))
    assert set(led) == {"l1.cypher", "s5.cypher", "55.cypher"}
