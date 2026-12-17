"""BackendInfo promotion: SMOKE_TESTED is an evidence claim, not a label.

Probe (2026-12-16): BackendInfo accepted SMOKE_TESTED for the
duckdb/kuzu/postgres stubs, for twin spellings of the validated
backends ("1adybug", "SQLite", "sqlite3") and for unknown names —
14 false attestations — and a hand-built pickle injected a plain
"smoke_tested" string status past __post_init__. Fix: only canonical
names with executable smoke coverage (ladybug, sqlite) may claim
SMOKE_TESTED; reconstruction (__reduce__/__setstate__) revalidates.
Weaker statuses stay open to future candidates.
"""

from __future__ import annotations

import copy
import pickle

import pytest

from fractal_lab.backends.base import BackendInfo, ValidationStatus
from fractal_lab.backends.duckdb_stub import DuckDBStub
from fractal_lab.backends.kuzu_stub import KuzuStub
from fractal_lab.backends.postgres_stub import PostgresStub

SMOKE = ValidationStatus.SMOKE_TESTED


@pytest.mark.parametrize(
    "name",
    [
        "duckdb", "kuzu", "postgres",  # the stubs themselves
        "DuckDB", "DUCKDB", "PostgreSQL", "kuzu-db",  # stub respellings
        "1adybug", "Ladybug", "LADYBUG",  # validated-backend twins
        "sq1ite", "SQLite", "SQLITE", "sqlite3",
        "futuredb", "neo4j",  # unknown / not lab-validated
    ],
)
def test_smoke_tested_refused_without_coverage(name):
    with pytest.raises(ValueError, match="smoke_tested"):
        BackendInfo(name=name, role="graph", status=SMOKE)


def test_canonical_validated_and_weaker_statuses_still_work():
    assert BackendInfo(name="ladybug", role="graph", status=SMOKE).status is SMOKE
    assert BackendInfo(name="sqlite", role="meta", status=SMOKE).status is SMOKE
    for stub in (DuckDBStub(), KuzuStub(), PostgresStub()):
        assert stub.info().status is ValidationStatus.STUB_NOT_VALIDATED
    future = BackendInfo(
        name="futuredb", role="candidate", status=ValidationStatus.NOT_CLAIMED
    )
    assert future.status is ValidationStatus.NOT_CLAIMED


def test_pickle_and_copy_roundtrip_revalidate():
    for info in (
        BackendInfo(name="ladybug", role="graph", status=SMOKE),
        BackendInfo(
            name="duckdb", role="graph",
            status=ValidationStatus.STUB_NOT_VALIDATED, notes="stub only",
        ),
    ):
        assert pickle.loads(pickle.dumps(info)) == info
        assert copy.copy(info) == info
        assert copy.deepcopy(info) == info


def test_forged_pickle_state_refused():
    # Hand-built protocol-0 pickle: __class__ + injected __dict__ state
    # with a plain-string status promoting the duckdb stub.
    payload = (
        b"cfractal_lab.backends.base\nBackendInfo\n)\x81}("
        b"S'name'\nS'duckdb'\nS'role'\nS'graph'\n"
        b"S'status'\nS'smoke_tested'\nS'notes'\nS''\nub."
    )
    with pytest.raises(ValueError):
        pickle.loads(payload)  # noqa: S301 - forged-state probe


def test_forged_state_extra_or_missing_field_refused():
    info = BackendInfo(name="ladybug", role="graph", status=SMOKE)
    with pytest.raises(ValueError):
        info.__setstate__({"name": "ladybug", "role": "graph", "status": SMOKE})
    with pytest.raises(ValueError):
        info.__setstate__(
            {"name": "ladybug", "role": "graph", "status": SMOKE,
             "notes": "", "admin": True}
        )
