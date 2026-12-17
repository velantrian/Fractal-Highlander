"""Attestation/mutation hardening (checker findings, 2026-12-16).

1. Nested mutation bypassed experience-model redaction and caps, and
   non-plain objects rode through as live caller references.
2. Cross-field semantics: "success" beside failures, a test verdict
   with no command, "complete" provenance recording nothing.
3. fact_store fact_id was a global namespace: a cross-owner duplicate
   error was an existence oracle and allowed squatting; a locked
   database leaked raw sqlite3 errors.
4. Stripping attestation keys from a backup manifest (downgrade)
   verified as if fully attested; legacy manifests looked the same.
"""
import copy
import json
import os
import pickle
import sqlite3

import pytest
from pydantic import ValidationError

from core.backup_manifest import MANIFEST_NAME, verify_manifest, write_manifest
from core.fact_store import FactStore
from experience.models import (
    ErrorEvent,
    ExperienceIngestRequest,
    ExperienceProvenance,
    ExperienceResult,
    TestRunEvent,
    ToolCallEvent,
    ToolCallProvenance,
)


# --- 1. nested mutation / non-plain objects -------------------------------

def test_stack_mutation_cannot_reenter_secret():
    req = ExperienceIngestRequest(
        stack={"api_key": "supersecretvalue123", "python": "3.11"})
    assert req.stack == {"api_key": "[REDACTED]", "python": "3.11"}
    with pytest.raises(TypeError):
        req.stack["api_key"] = "mutatedsecret"
    with pytest.raises(TypeError):
        req.stack.update({"api_key": "mutatedsecret"})
    assert "mutatedsecret" not in req.model_dump_json()


def test_nested_args_and_child_lists_are_immutable():
    req = ExperienceIngestRequest(tool_calls=[
        ToolCallEvent(tool="shell", args={"nested": {"n": 1}, "xs": [1]})])
    with pytest.raises(TypeError):
        req.tool_calls.append(ToolCallEvent(tool="extra"))
    with pytest.raises(TypeError):
        req.tool_calls[0].args["api_key"] = "mutatedsecret"
    with pytest.raises(TypeError):
        req.tool_calls[0].args["nested"]["n"] = 99
    with pytest.raises(TypeError):
        req.tool_calls[0].args["xs"].append(2)
    with pytest.raises(ValidationError):
        req.status = "failure"
    assert req.tool_calls[0].args == {"nested": {"n": 1}, "xs": [1]}


def test_child_cap_cannot_be_exceeded_by_appending():
    req = ExperienceIngestRequest(
        tool_calls=[ToolCallEvent(tool=f"t{i}") for i in range(1000)])
    with pytest.raises(TypeError):
        req.tool_calls.append(ToolCallEvent(tool="one-too-many"))
    assert len(req.tool_calls) == 1000


def test_result_items_and_tag_lists_immutable():
    result = ExperienceResult(items=[{"a": [1]}])
    with pytest.raises(TypeError):
        result.items.append({"b": 1})
    with pytest.raises(TypeError):
        result.items[0]["a"].append(2)
    prov = ToolCallProvenance(capabilities=["read"])
    with pytest.raises(TypeError):
        prov.capabilities.append("write")


def test_copy_and_pickle_stay_frozen():
    req = ExperienceIngestRequest(stack={"a": {"b": 1}},
                                  affected_files=["x.py"])
    for clone in (copy.deepcopy(req), pickle.loads(pickle.dumps(req))):
        assert clone.stack == {"a": {"b": 1}}
        with pytest.raises(TypeError):
            clone.stack["c"] = 2
        with pytest.raises(TypeError):
            clone.affected_files.append("y.py")


class _Box:
    pass


@pytest.mark.parametrize("bad", [_Box(), bytearray(b"x"), b"x",
                                 {"inner": _Box()}, [_Box()]])
def test_non_plain_objects_refused_in_args_and_stack(bad):
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="t", args={"value": bad})
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(stack={"value": bad})
    with pytest.raises(ValidationError):
        ExperienceResult(items=[{"value": bad}])


def test_plain_data_still_accepted_and_serialises():
    req = ExperienceIngestRequest(
        stack={"python": "3.11", "flags": ["a", 1, True, None, 1.5]},
        tool_calls=[ToolCallEvent(
            tool="t", args={"bad": {1, 2, 3}, "pair": (1, "x")})])
    assert req.tool_calls[0].args["bad"] == {1, 2, 3}
    assert json.loads(req.model_dump_json())["stack"]["python"] == "3.11"


# --- 2. cross-field semantics ----------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"tool_calls": [ToolCallEvent(tool="shell", exit_code=1)]},
    {"test_runs": [TestRunEvent(command="pytest -q", passed=False)]},
    {"errors": [ErrorEvent(error_type="RuntimeError")]},
    {"error_type": "RuntimeError"},
])
def test_success_contradicting_children_refused(kwargs):
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(status="success", **kwargs)
    # The same evidence is honest as a partial run.
    assert ExperienceIngestRequest(
        status="partial", **kwargs).status == "partial"


def test_success_with_clean_children_still_accepted():
    req = ExperienceIngestRequest(
        status="success",
        tool_calls=[ToolCallEvent(tool="shell", exit_code=0)],
        test_runs=[TestRunEvent(command="pytest -q", passed=True)])
    assert req.status == "success"


@pytest.mark.parametrize("passed", [True, False])
def test_test_verdict_requires_command(passed):
    with pytest.raises(ValidationError):
        TestRunEvent(command="", passed=passed)
    with pytest.raises(ValidationError):
        TestRunEvent(command="   ", passed=passed)
    assert TestRunEvent(command="").passed is None  # no verdict, no claim


def test_complete_provenance_requires_key_fields():
    with pytest.raises(ValidationError):
        ExperienceProvenance(provenance_state="complete")
    with pytest.raises(ValidationError):
        ExperienceProvenance(provider="p", model="m",
                             provenance_state="complete")
    ok = ExperienceProvenance(
        provider="p", model="m", runtime_id="r", environment_id="e",
        provenance_state="complete")
    assert ok.provenance_state == "complete"
    assert ExperienceProvenance(
        provenance_state="partial").provenance_state == "partial"


def test_complete_tool_provenance_requires_key_fields():
    with pytest.raises(ValidationError):
        ToolCallProvenance(provenance_state="complete")
    ok = ToolCallProvenance(
        canonical_tool_id="tool.shell", tool_version="1",
        tool_schema_digest="sha", provenance_state="complete")
    assert ok.provenance_state == "complete"


# --- 3. fact_store owner-scoped ids -----------------------------------------

def test_same_fact_id_under_different_owners(tmp_path):
    store = FactStore(tmp_path / "facts.db")
    assert store.write_fact("alice", "alice fact", fact_id="F1") == "F1"
    # No oracle, no squatting: bob's identical id is simply his own.
    assert store.write_fact("bob", "bob fact", fact_id="F1") == "F1"
    with pytest.raises(ValueError, match="duplicate"):
        store.write_fact("alice", "again", fact_id="F1")
    assert [r.source.text for r in store.records("alice")] == ["alice fact"]
    assert [r.source.text for r in store.records("bob")] == ["bob fact"]
    # Grants stay inside the owner's namespace.
    assert store.grant_recipient("bob", "F1", "carol") is True
    assert store.records("alice")[0].allowed_recipients == ()
    assert store.records("bob")[0].allowed_recipients == ("carol",)
    store.close()


def test_legacy_global_id_store_migrates_in_place(tmp_path):
    db = tmp_path / "facts.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE facts (
            fact_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            text TEXT NOT NULL,
            allowed_recipients TEXT NOT NULL DEFAULT '[]',
            observed_by TEXT NOT NULL DEFAULT '[]'
        )""")
    conn.execute("INSERT INTO facts VALUES ('F1','alice','kept',"
                 "'[\"wife\"]','[\"alice\"]')")
    conn.commit()
    conn.close()

    store = FactStore(db)
    records = store.records("alice")
    assert [r.source.text for r in records] == ["kept"]
    assert records[0].allowed_recipients == ("wife",)
    assert store.write_fact("bob", "bob fact", fact_id="F1") == "F1"
    store.close()

    store = FactStore(db)  # migrated schema reopens cleanly
    assert len(store.records("alice")) == 1
    assert len(store.records("bob")) == 1
    store.close()


def test_locked_database_is_honest_value_error(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    fid = store.write_fact("alice", "fact")
    store._conn.execute("PRAGMA busy_timeout=100")
    other = sqlite3.connect(db)
    other.execute("BEGIN IMMEDIATE")
    other.execute("UPDATE facts SET text=text")
    try:
        with pytest.raises(ValueError, match="locked"):
            store.grant_recipient("alice", fid, "wife")
        with pytest.raises(ValueError, match="locked"):
            store.write_fact("alice", "another")
    finally:
        other.rollback()
        other.close()
    # Store is usable again after the lock clears.
    assert store.grant_recipient("alice", fid, "wife") is True
    store.close()


# --- 4. backup manifest attestation level -----------------------------------

def _backup(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    (tmp_path / "sub").mkdir()
    write_manifest(tmp_path)
    return tmp_path / MANIFEST_NAME


def test_full_manifest_reports_full_attestation(tmp_path):
    _backup(tmp_path)
    result = verify_manifest(tmp_path)
    assert result["status"] == "HASHES_VERIFIED"
    assert result["attestation_level"] == "full"
    assert set(result["mode_checks"].values()) == {"performed"}
    assert result["warnings"] == []


def test_downgraded_manifest_reports_partial_attestation(tmp_path):
    manifest = _backup(tmp_path)
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    for key in ("directories", "directory_modes", "root_mode",
                "manifest_mode"):
        del saved[key]
    for entry in saved["files"]:
        del entry["mode"]
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    # Tampering the downgrade hides: world-writable file/manifest and
    # an extra empty directory no longer mismatch -- but the result
    # must say those checks were not performed.
    os.chmod(tmp_path / "db.dump", 0o777)
    os.chmod(manifest, 0o666)
    (tmp_path / "extra").mkdir()
    result = verify_manifest(tmp_path)
    assert result["status"] == "HASHES_VERIFIED"  # hashes did verify
    assert result["attestation_level"] == "partial"
    assert set(result["mode_checks"].values()) == {"not_performed"}
    assert len(result["warnings"]) == 5


def test_legacy_manifest_reports_partial_attestation(tmp_path):
    # A manifest that never had the keys (legacy) gets the same honest
    # partial status as a downgraded one: they are indistinguishable.
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    manifest = _backup(tmp_path)
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    legacy = {key: saved[key] for key in
              ("format", "database_consistency", "restore")}
    legacy["files"] = [{key: entry[key] for key in
                        ("path", "bytes", "sha256")}
                       for entry in saved["files"]]
    manifest.write_text(json.dumps(legacy), encoding="utf-8")
    result = verify_manifest(tmp_path)
    assert result["attestation_level"] == "partial"
    assert result["mode_checks"]["file_modes"] == "not_performed"
    assert result["warnings"]


def test_partially_stripped_manifest_names_missing_checks(tmp_path):
    manifest = _backup(tmp_path)
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    del saved["root_mode"]
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    result = verify_manifest(tmp_path)
    assert result["attestation_level"] == "partial"
    assert result["mode_checks"]["root_mode"] == "not_performed"
    assert result["mode_checks"]["file_modes"] == "performed"
    assert len(result["warnings"]) == 1
    assert "root_mode" in result["warnings"][0]
