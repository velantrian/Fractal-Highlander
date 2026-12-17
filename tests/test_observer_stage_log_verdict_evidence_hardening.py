"""Stage log verdict/evidence/direction consistency hardening.

A stage journal that attests ``supported``/``refuted`` with no evidence,
commits a direction on an open/unknown verdict, duplicates evidence,
lets a refuter rest on the premise it refutes, or lets a new conclusion
depend on a withdrawn/refuted entry is monologue wearing a check's
clothes -- exactly what this module exists to refuse.
"""
import pytest

from core.observer_stage_log import StageEntry, StageLog


def entry(stage_id="s1", topic="architecture", **overrides):
    fields = dict(
        stage_id=stage_id, stage="Assess", topic=topic,
        claim="Claim text", check="Check text", verdict="supported",
        decision="Decision text", falsifier="Falsifier text",
        evidence=("ev1",))
    fields.update(overrides)
    return StageEntry(**fields)


@pytest.mark.parametrize("verdict", ["supported", "refuted"])
def test_decided_verdict_requires_evidence(verdict):
    with pytest.raises(ValueError, match="evidence"):
        entry(verdict=verdict, evidence=())


@pytest.mark.parametrize("verdict", ["open", "unknown"])
def test_undecided_verdict_may_have_no_evidence_yet(verdict):
    assert entry(verdict=verdict, evidence=()).verdict == verdict


@pytest.mark.parametrize("verdict", ["open", "unknown", "refuted"])
def test_committed_direction_requires_supported_verdict(verdict):
    with pytest.raises(ValueError, match="committed"):
        entry(verdict=verdict, direction="committed")


def test_committed_supported_and_reversed_supported_stay_legal():
    assert entry(direction="committed").direction == "committed"
    # Reversing direction is not refuting the claim (existing contract).
    assert entry(direction="reversed",
                 return_loop_reason="scope changed").direction == "reversed"


def test_duplicate_evidence_refused():
    with pytest.raises(ValueError, match="duplicate evidence"):
        entry(evidence=("ev1", "ev1"))
    with pytest.raises(ValueError, match="duplicate evidence"):
        entry(evidence=("Evidence A", "evidence a"))


def test_refuter_cannot_depend_on_premise_it_refutes():
    with pytest.raises(ValueError, match="refutes"):
        entry("r", verdict="refuted", refutes="premise",
              dependencies=("premise",))


def test_new_entry_cannot_depend_on_withdrawn_premise():
    log = StageLog()
    log.append(entry("premise"))
    log.append(entry("r1", verdict="refuted", refutes="premise"))
    with pytest.raises(ValueError, match="withdrawn|refuted"):
        log.append(entry("new", dependencies=("premise",)))
    assert len(log) == 2


def test_new_entry_cannot_depend_on_refuted_verdict_entry():
    log = StageLog()
    log.append(entry("bad", verdict="refuted"))
    with pytest.raises(ValueError, match="withdrawn|refuted"):
        log.append(entry("new", dependencies=("bad",)))
    assert len(log) == 1


def test_own_refuted_verdict_does_not_stand_but_refutation_does():
    log = StageLog()
    log.append(entry("premise"))
    log.append(entry("bad", topic="experiment", verdict="refuted"))
    log.append(entry("r1", topic="licensing", verdict="refuted",
                     refutes="premise"))
    assert "bad" in log.withdrawn_ids()
    assert "premise" in log.withdrawn_ids()
    assert log.standing_ids() == ("r1",)


def test_legal_flow_still_stands():
    log = StageLog()
    log.append(entry("s1"))
    log.append(entry("s2", dependencies=("s1",), direction="committed"))
    log.append(entry("s3", topic="licensing", verdict="open",
                     evidence=()))
    assert log.standing_ids() == ("s1", "s2", "s3")
    assert log.withdrawn_ids() == ()
