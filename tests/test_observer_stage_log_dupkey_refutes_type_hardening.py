"""Duplicate-JSON-key and refutes-type hardening for the stage log.

json.loads is last-wins: a journal line carrying a forged first
"entry"/"hash" pair and the honest pair second validated against
the hash chain, while first-wins parsers and a human auditor read
the forged record -- the chain attested an ambiguous line.  A falsy
non-str ``refutes`` (0/False/[]/{}/None) silently became "", a
refutation attested as no refutation.  NaN/Infinity constants and
unbounded lines are refused before parsing (probed 2026-12-17).
"""
import json

import pytest

from core.observer_stage_log import StageEntry, StageLog


def entry(stage_id="s1", **kw):
    base = dict(stage_id=stage_id, stage="Verify", topic="licensing",
                claim="claim text", check="check text",
                verdict="supported", decision="decide",
                falsifier="counterexample", evidence=("source one",))
    base.update(kw)
    return StageEntry(**base)


def honest_line(tmp_path):
    path = tmp_path / "log.jsonl"
    log = StageLog(path)
    log.append(entry())
    return path, path.read_text(encoding="utf-8").strip()


@pytest.mark.parametrize("bad", [0, False, [], {}, None, 0.0, 123])
def test_refutes_must_be_text(bad):
    with pytest.raises(ValueError, match="refutes must be text"):
        entry(refutes=bad)


def test_refutes_empty_and_honest_still_work():
    assert entry(refutes="").refutes == ""
    log = StageLog()
    log.append(entry("premise"))
    log.append(entry("r1", verdict="refuted", refutes="premise"))
    assert log.withdrawn_ids() == ("premise",)


def test_duplicate_top_level_keys_refused_on_load(tmp_path):
    path, honest = honest_line(tmp_path)
    record = json.loads(honest)
    forged = dict(record["entry"], claim="FORGED claim")
    dup = ('{"entry": ' + json.dumps(forged) +
           ', "hash": "deadbeef", "prev_hash": "forged", "entry": ' +
           json.dumps(record["entry"]) + ', "hash": ' +
           json.dumps(record["hash"]) + ', "prev_hash": ""}')
    path.write_text(dup + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        StageLog(path)


def test_duplicate_nested_entry_keys_refused_on_load(tmp_path):
    path, honest = honest_line(tmp_path)
    record = json.loads(honest)
    inner = '{"claim": "FORGED claim", ' + json.dumps(record["entry"])[1:]
    line = ('{"prev_hash": "", "hash": ' + json.dumps(record["hash"]) +
            ', "entry": ' + inner + '}')
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        StageLog(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_json_constants_refused_on_load(tmp_path, constant):
    path, honest = honest_line(tmp_path)
    record = json.loads(honest)
    path.write_text(
        '{"prev_hash": "", "hash": ' + constant + ', "entry": ' +
        json.dumps(record["entry"]) + '}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        StageLog(path)


def test_oversized_line_refused_before_parsing(tmp_path):
    path, honest = honest_line(tmp_path)
    record = json.loads(honest)
    big = dict(record["entry"], claim="x" * 2_000_000)
    path.write_text(json.dumps(
        {"prev_hash": "", "hash": "x", "entry": big}) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="line too long"):
        StageLog(path)


def test_honest_journal_still_reloads(tmp_path):
    path, _ = honest_line(tmp_path)
    reloaded = StageLog(path)
    assert len(reloaded) == 1
    assert reloaded.entries[0].claim == "claim text"
