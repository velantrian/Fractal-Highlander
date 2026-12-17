"""StageLog loader refusals + incremental withdrawn view (2026-12-17).

Probed holes: hostile __fspath__ BaseException escaped verbatim with
its secret; deeply nested JSON raised RecursionError out of the
loader instead of a clean refusal; invalid UTF-8 escaped as a raw
codec error.  Speed: append() recomputed the withdrawn view from
scratch (dependents() children-rebuild per refuted entry) on every
append -- 600 mixed entries took 7.7s vs 0.096s for an 800 chain.
The maintained incremental view must match the old derived order
exactly, including after reload.
"""
import random
import time

import pytest

from core.observer import _identity_key
from core.observer_stage_log import StageEntry, StageLog

SECRET = "SECRET-stage-log"


def _entry(i, verdict="supported", deps=(), refutes=""):
    return StageEntry(
        stage_id=f"s{i}", stage="st", topic=f"t{i}", claim="c",
        check="k", verdict=verdict, decision="d", falsifier="f",
        evidence=("ev",), dependencies=deps, refutes=refutes)


class _Boom(BaseException):
    pass


@pytest.mark.parametrize("exc", [_Boom(SECRET), KeyboardInterrupt(SECRET),
                                 SystemExit(SECRET)])
def test_hostile_fspath_refused_cleanly(exc):
    class HostilePath:
        def __fspath__(self):
            raise exc
    with pytest.raises(ValueError) as caught:
        StageLog(HostilePath())
    assert SECRET not in str(caught.value)


def test_unusable_path_type_refused_cleanly():
    with pytest.raises(ValueError):
        StageLog(12345)


def test_deeply_nested_json_refused_not_recursion_crash(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text("[" * 20000 + "]" * 20000 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        StageLog(path)


def test_invalid_utf8_refused_with_line_context(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_bytes(b'{"x":"\xff\xfe"}\n')
    with pytest.raises(ValueError, match="invalid UTF-8"):
        StageLog(path)


def _old_withdrawn(log):
    withdrawn, seen = [], set()
    for entry in log.entries:
        if entry.verdict == "refuted" and not entry.refutes:
            for dep_id in log.dependents(entry.stage_id):
                key = _identity_key(dep_id)
                if key not in seen:
                    seen.add(key)
                    withdrawn.append(dep_id)
            key = _identity_key(entry.stage_id)
            if key not in seen:
                seen.add(key)
                withdrawn.append(entry.stage_id)
        if entry.refutes:
            for dep_id in log.dependents(entry.refutes):
                key = _identity_key(dep_id)
                if key not in seen and key != _identity_key(entry.stage_id):
                    seen.add(key)
                    withdrawn.append(dep_id)
            key = _identity_key(entry.refutes)
            if key not in seen:
                seen.add(key)
                withdrawn.append(entry.refutes)
    return tuple(withdrawn)


def test_incremental_withdrawn_matches_derived_on_random_logs():
    rng = random.Random(42)
    for _ in range(60):
        log, i = StageLog(), 0
        for _step in range(rng.randint(1, 30)):
            standing = list(log.standing_ids())
            action = rng.choice(["add", "add", "refute", "bad"])
            try:
                if action == "refute" and standing:
                    log.append(_entry(i, verdict="refuted",
                                      refutes=rng.choice(standing)))
                elif action == "bad":
                    log.append(_entry(i, verdict="refuted"))
                else:
                    deps = tuple(rng.sample(
                        standing,
                        min(len(standing), rng.randint(0, 2)))) \
                        if standing else ()
                    log.append(_entry(i, deps=deps))
            except ValueError:
                pass
            i += 1
            assert log.withdrawn_ids() == _old_withdrawn(log)


def test_withdrawn_survives_reload_and_refuter_stands(tmp_path):
    path = tmp_path / "log.jsonl"
    log = StageLog(path)
    log.append(_entry(0))
    log.append(_entry(1, deps=("s0",)))
    log.append(_entry(2, deps=("s1",)))
    log.append(_entry(3, verdict="refuted", refutes="s0"))
    assert set(log.withdrawn_ids()) == {"s0", "s1", "s2"}
    assert log.standing_ids() == ("s3",)
    reloaded = StageLog(path)
    assert reloaded.withdrawn_ids() == log.withdrawn_ids()
    assert reloaded.standing_ids() == ("s3",)
    with pytest.raises(ValueError, match="withdrawn"):
        reloaded.append(_entry(4, deps=("s1",)))


def test_mixed_refuted_append_is_not_quadratic():
    log = StageLog()
    started = time.perf_counter()
    for i in range(600):
        verdict = "refuted" if i % 2 else "supported"
        deps = (f"s{i - 2}",) if i >= 2 and i % 2 == 0 else ()
        log.append(_entry(i, verdict=verdict, deps=deps))
    elapsed = time.perf_counter() - started
    assert len(log.withdrawn_ids()) == 300
    # Was 7.7s before the incremental view; generous bound for CI.
    assert elapsed < 2.0
