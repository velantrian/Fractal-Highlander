"""Refuter-dependency and evidence-twin hardening for the stage log.

A refuting entry stands by design (its verdict names its target), so
it must not depend on a conclusion its own refutation withdraws --
otherwise it stands on a withdrawn premise.  Evidence items that are
skeleton twins of each other are one attestation spelled twice, not
two independent evidence items.
"""
import pytest

from core.observer_stage_log import StageEntry, StageLog


def entry(stage_id, verdict="supported", dependencies=(), refutes="",
          evidence=("ev1",), topic="t"):
    return StageEntry(
        stage_id=stage_id, stage="s", topic=topic, claim="c", check="k",
        verdict=verdict, decision="d", falsifier="f", evidence=evidence,
        dependencies=dependencies, refutes=refutes)


def test_refuter_cannot_depend_on_dependent_of_refuted_premise():
    log = StageLog()
    log.append(entry("a"))
    log.append(entry("b", dependencies=("a",)))
    with pytest.raises(ValueError, match="withdraws"):
        log.append(entry("c", verdict="refuted", dependencies=("b",),
                         refutes="a"))
    assert log.standing_ids() == ("a", "b")


def test_refuter_cannot_depend_on_transitive_dependent():
    log = StageLog()
    log.append(entry("a"))
    log.append(entry("b", dependencies=("a",)))
    log.append(entry("c", dependencies=("b",)))
    with pytest.raises(ValueError, match="withdraws"):
        log.append(entry("d", verdict="refuted", dependencies=("c",),
                         refutes="a"))


def test_refuter_may_depend_on_unrelated_stage():
    log = StageLog()
    log.append(entry("a"))
    log.append(entry("b", dependencies=("a",)))
    log.append(entry("x"))
    log.append(entry("c", verdict="refuted", dependencies=("x",),
                     refutes="a"))
    assert log.standing_ids() == ("x", "c")
    assert set(log.withdrawn_ids()) == {"a", "b"}


def test_evidence_skeleton_twin_is_duplicate():
    with pytest.raises(ValueError, match="duplicate evidence"):
        entry("a", evidence=("evidence-1", "еvidence-1"))


def test_distinct_evidence_still_accepted():
    e = entry("a", evidence=("café note", "cafe note", "ev2"))
    assert len(e.evidence) == 3
