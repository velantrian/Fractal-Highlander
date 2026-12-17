"""Seal ambiguity/deletion + schema attestation (2026-12-16 checker).

CSV-joined seals: ("wife,travel_agent",) sealed identically to
("wife","travel_agent"), so splitting a comma id opened a denied
fact without touching the seal. Deleting _seal/_gate_seal was
re-blessed by __post_init__ re-runs in decide/_validate_records.
fact_store schema attestation checked only object/column names:
COLLATE NOCASE / INTEGER affinity / no-PK schemas merged owners.
"""
import sqlite3

import pytest

from core.access_gate import (AccessRequest, GateResult, MemoryFact,
                              decide, gate_facts, gate_metadata_seal)
from core.agent_v6 import CorpusRecord, HostToolbox
from core.fact_store import FactStore
from core.verifier import Source


def test_comma_recipient_cannot_split_into_two():
    fact = MemoryFact("F1", "velan", "SECRET",
                      ("wife,travel_agent",), ("velan",))
    assert not decide(fact, AccessRequest("velan", "travel_agent")).allowed
    object.__setattr__(fact, "allowed_recipients",
                       ("wife", "travel_agent"))
    with pytest.raises(ValueError):
        decide(fact, AccessRequest("velan", "travel_agent"))


def test_comma_observer_cannot_split_off_ego_block():
    fact = MemoryFact("F1", "velan", "SECRET", ("wife",),
                      ("velan,other",))
    assert not decide(fact, AccessRequest("velan", "wife")).allowed
    object.__setattr__(fact, "observed_by", ("velan", "other"))
    with pytest.raises(ValueError):
        decide(fact, AccessRequest("velan", "wife"))


def test_gate_metadata_seal_is_unambiguous():
    assert gate_metadata_seal(("wife,travel_agent",), ()) != \
        gate_metadata_seal(("wife", "travel_agent"), ())
    assert gate_metadata_seal(("wife",), ("a,b",)) != \
        gate_metadata_seal(("wife",), ("a", "b"))


def test_deleted_request_seal_not_reblessed():
    fact = MemoryFact("F1", "velan", "SECRET", ("wife",), ())
    req = AccessRequest("velan", "travel_agent")
    assert not decide(fact, req).allowed
    object.__delattr__(req, "_seal")
    object.__setattr__(req, "requester_id", "wife")
    with pytest.raises(ValueError):
        decide(fact, req)


def test_none_request_seal_not_reblessed():
    fact = MemoryFact("F1", "velan", "SECRET", ("wife",), ())
    req = AccessRequest("velan", "travel_agent")
    object.__setattr__(req, "_seal", None)
    object.__setattr__(req, "requester_id", "wife")
    with pytest.raises(ValueError):
        decide(fact, req)


def test_deleted_record_gate_seal_not_reblessed():
    rec = CorpusRecord(Source("DOC1", "SECRET 481516", owner_scope="velan"),
                       "DOC1", allowed_recipients=("wife",))
    object.__setattr__(rec, "allowed_recipients", ("travel_agent",))
    object.__delattr__(rec, "_gate_seal")
    with pytest.raises(ValueError):
        HostToolbox([rec], owner_scope="velan",
                    requester_id="travel_agent")


def test_gate_facts_refuses_duplicate_fact_ids():
    a = MemoryFact("F1", "velan", "one", ("wife",), ())
    b = MemoryFact("F1", "velan", "two", (), ())
    with pytest.raises(ValueError):
        gate_facts([a, b], AccessRequest("velan", "wife"))
    with pytest.raises(ValueError):
        GateResult((a, a), ())
    with pytest.raises(ValueError):
        GateResult((), ("F1", "F1"))


def test_forged_objects_raise_value_error():
    req = AccessRequest("velan", "wife")
    with pytest.raises(ValueError):
        decide(object.__new__(MemoryFact), req)
    fact = MemoryFact("F1", "velan", "SECRET", ("wife",), ())
    with pytest.raises(ValueError):
        decide(fact, object.__new__(AccessRequest))


@pytest.mark.parametrize("schema", [
    "CREATE TABLE facts (fact_id, owner_id COLLATE NOCASE, text,"
    " allowed_recipients, observed_by)",
    "CREATE TABLE facts (fact_id TEXT, owner_id INTEGER, text TEXT,"
    " allowed_recipients TEXT, observed_by TEXT)",
    "CREATE TABLE facts (fact_id TEXT, owner_id TEXT, text TEXT,"
    " allowed_recipients TEXT, observed_by TEXT,"
    " extra TEXT GENERATED ALWAYS AS ('x') VIRTUAL)",
    "CREATE TABLE facts (fact_id TEXT PRIMARY KEY, owner_id TEXT,"
    " text TEXT, allowed_recipients TEXT CHECK(allowed_recipients='[]'),"
    " observed_by TEXT)",
])
def test_tampered_schema_refused(tmp_path, schema):
    db = tmp_path / "facts.db"
    conn = sqlite3.connect(db)
    conn.execute(schema)
    conn.commit(); conn.close()
    with pytest.raises(ValueError):
        FactStore(db)


def test_deeply_nested_audience_json_value_error(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    store.write_fact("velan", "secret")
    store.close()
    conn = sqlite3.connect(db)
    conn.execute("UPDATE facts SET allowed_recipients=?",
                 ("[" * 10000 + "]" * 10000,))
    conn.commit(); conn.close()
    with pytest.raises(ValueError):
        FactStore(db).records("velan")


def test_invalid_utf8_text_value_error(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    store.write_fact("velan", "secret")
    store.close()
    conn = sqlite3.connect(db)
    conn.execute("UPDATE facts SET text=CAST(x'fffe61' AS TEXT)")
    conn.commit(); conn.close()
    with pytest.raises(ValueError):
        FactStore(db).records("velan")


def test_use_after_close_value_error(tmp_path):
    store = FactStore(tmp_path / "facts.db")
    store.close()
    with pytest.raises(ValueError):
        store.records("velan")
    with pytest.raises(ValueError):
        store.write_fact("velan", "secret")
