"""Planted hostile globals/state must not attest or leak (2026-12-17).

core.observer_stage_log consulted plain module globals directly: an
always-True ``__contains__`` planted in VERDICTS/DIRECTIONS attested
a bogus verdict/direction, an always-True ``__eq__`` in _FIELDS
attested an extra schema field, raising registries/caps leaked
KeyboardInterrupt+secret, and planted caps widened the evidence /
dependency / line bounds.  Planted StageLog containers
(_by_key/_withdrawn_keys/_entries/_withdrawn), a hostile-str
_last_hash and a foreign _path likewise leaked or hid standing
stages.  The module now consults sealed import-time copies and
exact-type-checks its state fail-closed before reading it.
"""
import pytest

import core.observer_stage_log as osl
from core.observer_stage_log import StageEntry, StageLog

SECRET = "SECRET-LEAK-1040"


def _entry(i=0, **kw):
    base = dict(stage_id=f"s{i}", stage="st", topic=f"t{i}", claim="c",
                check="k", verdict="supported", decision="d",
                falsifier="f", evidence=("ev",))
    base.update(kw)
    return StageEntry(**base)


class _AlwaysContains:
    def __contains__(self, item):
        return True

    def __iter__(self):
        return iter(["open"])


class _RaisingContains:
    def __contains__(self, item):
        raise KeyboardInterrupt(SECRET)

    def __iter__(self):
        raise KeyboardInterrupt(SECRET)


class _EqTrue:
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 1


class _EqRaise:
    def __eq__(self, other):
        raise KeyboardInterrupt(SECRET)

    def __hash__(self):
        return 1


class _LtRaise:
    def __lt__(self, other):
        raise KeyboardInterrupt(SECRET)

    def __gt__(self, other):
        raise KeyboardInterrupt(SECRET)


def test_control_honest_entry_and_log():
    log = StageLog()
    log.append(_entry(0))
    assert log.get("s0") is not None
    assert log.standing_ids() == ("s0",)
    assert len(log) == 1 and len(log.entries) == 1


@pytest.mark.parametrize("planted", [_AlwaysContains(), _RaisingContains()])
def test_planted_verdicts_do_not_attest_bogus(monkeypatch, planted):
    monkeypatch.setattr(osl, "VERDICTS", planted)
    with pytest.raises(ValueError) as caught:
        _entry(1, verdict="bogus")
    assert SECRET not in str(caught.value)
    assert _entry(1).verdict == "supported"


@pytest.mark.parametrize("planted", [_AlwaysContains(), _RaisingContains()])
def test_planted_directions_do_not_attest_bogus(monkeypatch, planted):
    monkeypatch.setattr(osl, "DIRECTIONS", planted)
    with pytest.raises(ValueError) as caught:
        _entry(1, direction="bogus")
    assert SECRET not in str(caught.value)
    assert _entry(1).direction == "open"


def test_planted_fields_eq_true_does_not_attest_extra_field(monkeypatch):
    monkeypatch.setattr(osl, "_FIELDS", _EqTrue())
    data = _entry(2).to_dict()
    data["forged"] = SECRET
    with pytest.raises(ValueError) as caught:
        StageEntry.from_dict(data)
    assert SECRET not in str(caught.value)


def test_planted_fields_eq_raise_honest_dict_still_loads(monkeypatch):
    monkeypatch.setattr(osl, "_FIELDS", _EqRaise())
    assert StageEntry.from_dict(_entry(2).to_dict()).stage_id == "s2"


def test_planted_max_evidence_does_not_widen_cap(monkeypatch):
    monkeypatch.setattr(osl, "_MAX_EVIDENCE", 10000)
    with pytest.raises(ValueError):
        _entry(3, evidence=tuple(f"e{i}" for i in range(65)))


def test_planted_max_evidence_raising_honest_entry(monkeypatch):
    monkeypatch.setattr(osl, "_MAX_EVIDENCE", _LtRaise())
    assert _entry(3).evidence == ("ev",)


def test_planted_max_dependencies_does_not_widen_cap(monkeypatch):
    monkeypatch.setattr(osl, "_MAX_DEPENDENCIES", 10000)
    with pytest.raises(ValueError):
        _entry(4, dependencies=tuple(f"d{i}" for i in range(257)))


def test_planted_max_dependencies_raising_honest_entry(monkeypatch):
    monkeypatch.setattr(osl, "_MAX_DEPENDENCIES", _LtRaise())
    assert _entry(4, dependencies=("d0",)).dependencies == ("d0",)


@pytest.mark.parametrize("planted", [_LtRaise(), 1])
def test_planted_max_line_chars_honest_load(monkeypatch, tmp_path, planted):
    path = tmp_path / "log.jsonl"
    log = StageLog(path)
    log.append(_entry(5))
    monkeypatch.setattr(osl, "_MAX_LINE_CHARS", planted)
    assert StageLog(path).standing_ids() == ("s5",)


class _RaisingDict(dict):
    def get(self, *a, **k):
        raise KeyboardInterrupt(SECRET)

    def __contains__(self, k):
        raise KeyboardInterrupt(SECRET)


class _AlwaysDict(dict):
    def __contains__(self, k):
        return True


class _RaisingSet(set):
    def __contains__(self, k):
        raise KeyboardInterrupt(SECRET)


class _AlwaysSet(set):
    def __contains__(self, k):
        return True


class _RaisingList(list):
    def __iter__(self):
        raise KeyboardInterrupt(SECRET)


class _HostileStr(str):
    def __add__(self, other):
        raise KeyboardInterrupt(SECRET)


class _HostilePath:
    def open(self, *a, **k):
        raise KeyboardInterrupt(SECRET)


def _log_with(attr, value):
    log = StageLog()
    log.append(_entry(6))
    setattr(log, attr, value)
    return log


@pytest.mark.parametrize("attr,value,call", [
    ("_by_key", _RaisingDict(), lambda log: log.get("s6")),
    ("_by_key", _AlwaysDict(), lambda log: log.append(_entry(7))),
    ("_withdrawn_keys", _RaisingSet(), lambda log: log.standing_ids()),
    ("_withdrawn_keys", _AlwaysSet(), lambda log: log.standing_ids()),
    ("_entries", _RaisingList(), lambda log: log.entries),
    ("_withdrawn", _RaisingList(), lambda log: log.withdrawn_ids()),
    ("_last_hash", _HostileStr("x"), lambda log: log.append(_entry(7))),
    ("_path", _HostilePath(), lambda log: log.append(_entry(7))),
])
def test_planted_state_refused_cleanly(attr, value, call):
    log = _log_with(attr, value)
    with pytest.raises(ValueError) as caught:
        call(log)
    assert SECRET not in str(caught.value)


def test_planted_by_key_foreign_entry_refused():
    log = StageLog()
    log.append(_entry(6))
    log._by_key = {"s6": _entry(9)}
    with pytest.raises(ValueError):
        log.get("s6")
