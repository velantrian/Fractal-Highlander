"""Non-JSON constants (NaN/Infinity) must be refused at parse time in
every strict parser, not merely by downstream type checks.

Probe 2026-12-17: derivation_verifier._strict_json promised "without
floats" via parse_float, but NaN/Infinity travel through parse_constant
and parsed to floats. backup_manifest / read_receipts / fact_store
refused them only incidentally via typed field checks.
"""
import hashlib
import json

import pytest

from core.backup_manifest import MANIFEST_NAME, _FORMAT, verify_manifest
from core.derivation_verifier import _strict_json
from core.fact_store import _stored_people
from core.read_receipts import ReadReceiptRejected, _parse_issued_sources

CONSTANTS = ["NaN", "Infinity", "-Infinity"]


@pytest.mark.parametrize("tok", CONSTANTS + ["[1, NaN]", '{"a": Infinity}'])
def test_strict_json_refuses_non_json_constants(tok):
    with pytest.raises(ValueError):
        _strict_json(tok)


def test_strict_json_still_parses_clean_and_refuses_floats():
    assert _strict_json("[112, \"x\"]") == [112, "x"]
    with pytest.raises(ValueError):
        _strict_json("1.5")


def _manifest_dir(tmp_path, raw):
    data = b"hello"
    (tmp_path / "a.txt").write_bytes(data)
    (tmp_path / MANIFEST_NAME).write_text(raw)
    return tmp_path


def _manifest_raw(replacement=None):
    data = b"hello"
    doc = {"format": _FORMAT, "database_consistency": "NOT_VERIFIED",
           "restore": "NOT_VERIFIED",
           "files": [{"path": "a.txt", "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest()}]}
    raw = json.dumps(doc)
    if replacement:
        raw = raw.replace('"bytes": 5', f'"bytes": {replacement}')
    return raw


@pytest.mark.parametrize("tok", CONSTANTS)
def test_backup_manifest_refuses_non_json_constants(tmp_path, tok):
    with pytest.raises(ValueError, match="not valid JSON"):
        verify_manifest(_manifest_dir(tmp_path, _manifest_raw(tok)))


def test_backup_manifest_clean_control_verifies(tmp_path):
    result = verify_manifest(_manifest_dir(tmp_path, _manifest_raw()))
    assert result["status"] == "HASHES_VERIFIED"


@pytest.mark.parametrize("tok", CONSTANTS)
def test_read_receipts_refuse_non_json_constants(tok):
    good = {"type": "Episodic", "uuid": "u1", "group_id": None,
            "sha256": "a" * 64}
    raw = json.dumps([good]).replace("null", tok)
    with pytest.raises(ReadReceiptRejected):
        _parse_issued_sources(raw)


def test_read_receipts_clean_control_parses():
    good = {"type": "Episodic", "uuid": "u1", "group_id": None,
            "sha256": "a" * 64}
    assert list(_parse_issued_sources(json.dumps([good]))) == ["u1"]


@pytest.mark.parametrize("tok", CONSTANTS)
def test_fact_store_refuses_non_json_constants(tok):
    with pytest.raises(ValueError, match="not valid JSON"):
        _stored_people(f'["wife", {tok}]', "audience")


def test_fact_store_clean_control_parses():
    assert _stored_people('["wife"]', "audience") == ("wife",)
