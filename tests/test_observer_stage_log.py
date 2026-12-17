"""Observer stage log: Qwen-style visible stages, checked not monologue."""
import json

import pytest

from core.observer_stage_log import StageEntry, StageLog


def entry(stage_id="s1", topic="architecture", **overrides):
    fields = dict(
        stage_id=stage_id,
        stage="Assess architectural limitations",
        topic=topic,
        claim="Prefix Observer tokens cannot see the task",
        hypothesis="Causal mask blocks later tokens",
        check="Inspect mask construction and token positions",
        alternative="Observer tokens after the task",
        evidence=("model.py: observer tokens prepended",),
        dependencies=(),
        verdict="supported",
        decision="Treat prefix tokens as a learned prompt, not an observer",
        falsifier="A test showing prefix tokens attend to task tokens",
    )
    fields.update(overrides)
    return StageEntry(**fields)


def test_valid_entry_appends_and_round_trips(tmp_path):
    path = tmp_path / "stage-log.jsonl"
    log = StageLog(path)
    log.append(entry())
    log.append(entry(
        "s2", topic="licensing", stage="Verify licensing terms",
        claim="Auditor role is not automatically a safe harbour",
        check="Read provider terms wording",
        verdict="open", decision="Keep corpus on open teachers",
        falsifier="Written permission or terms allowing this use",
        dependencies=("s1",)))
    assert len(log) == 2
    assert log.get("s2").dependencies == ("s1",)
    reloaded = StageLog(path)
    assert [e.stage_id for e in reloaded.entries] == ["s1", "s2"]
    assert reloaded.entries[0].falsifier.startswith("A test showing")


@pytest.mark.parametrize("field", ["falsifier", "verdict", "claim",
                                   "check", "decision", "stage"])
def test_missing_required_field_refused(field):
    with pytest.raises(ValueError):
        entry(**{field: ""})


def test_unknown_verdict_and_direction_refused():
    with pytest.raises(ValueError):
        entry(verdict="probably")
    with pytest.raises(ValueError):
        entry(direction="sideways")


def test_dependency_on_unknown_stage_refused():
    log = StageLog()
    with pytest.raises(ValueError, match="unknown stage"):
        log.append(entry(dependencies=("ghost",)))
    assert len(log) == 0


def test_duplicate_stage_id_refused():
    log = StageLog()
    log.append(entry())
    with pytest.raises(ValueError, match="duplicate"):
        log.append(entry())


def test_return_loop_needs_reason_and_records_it():
    log = StageLog()
    log.append(entry("s1", topic="licensing"))
    log.append(entry("s2", topic="experiment"))
    # Coming back to licensing after leaving it: silent loop refused.
    with pytest.raises(ValueError, match="return_loop_reason"):
        log.append(entry("s3", topic="licensing"))
    log.append(entry(
        "s3", topic="licensing",
        return_loop_reason="Search results changed the legal scope",
        direction="reversed"))
    assert [e.stage_id for e in log.return_loops()] == ["s3"]
    # Staying on the same topic is not a return loop.
    log.append(entry("s4", topic="licensing"))


def test_reversed_direction_needs_reason():
    with pytest.raises(ValueError, match="return_loop_reason"):
        entry(direction="reversed")


def test_refuted_premise_withdraws_dependent_conclusions():
    log = StageLog()
    log.append(entry("premise", topic="architecture"))
    log.append(entry("conclusion", topic="experiment",
                     dependencies=("premise",)))
    log.append(entry("downstream", topic="experiment",
                     dependencies=("conclusion",)))
    log.append(entry("independent", topic="licensing"))
    assert log.withdrawn_ids() == ()
    log.append(entry(
        "refutation", topic="architecture", verdict="refuted",
        refutes="premise",
        claim="Premise was wrong: tokens do see the task",
        decision="Withdraw conclusions resting on the premise",
        falsifier="Reproduction of the original mask behaviour",
        return_loop_reason="New mask test contradicts the premise"))
    withdrawn = set(log.withdrawn_ids())
    assert withdrawn == {"premise", "conclusion", "downstream"}
    assert set(log.standing_ids()) == {"independent", "refutation"}
    # History is append-only: nothing was deleted.
    assert len(log) == 5


def test_refutes_unknown_stage_and_wrong_verdict_refused():
    log = StageLog()
    log.append(entry())
    with pytest.raises(ValueError, match="refutes unknown"):
        log.append(entry("r1", verdict="refuted", refutes="ghost"))
    with pytest.raises(ValueError, match="verdict='refuted'"):
        entry("r2", verdict="supported", refutes="s1")


def test_tampered_journal_refused_on_load(tmp_path):
    path = tmp_path / "stage-log.jsonl"
    log = StageLog(path)
    log.append(entry())
    record = json.loads(path.read_text(encoding="utf-8"))
    record["entry"]["verdict"] = "unknown"  # rewrite history quietly
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        StageLog(path)


def test_schema_is_exact_no_extra_or_missing_keys():
    data = entry().to_dict()
    with pytest.raises(ValueError):
        StageEntry.from_dict({**data, "monologue": "free-form thinking"})
    del data["falsifier"]
    with pytest.raises(ValueError):
        StageEntry.from_dict(data)
