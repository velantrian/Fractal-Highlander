"""Backfill hostile-isinstance hardening (2026-12-17).

scripts/backfill_episode_embeddings.py re-validates driver records
before episode content leaves to an external embedder, but the record
surface itself was bare isinstance/getattr/get/==: a hostile __class__
property, records property or dying iterator raised secret-bearing
KeyboardInterrupt/SystemExit/custom BaseException verbatim past
except Exception, a dict-subclass get() swapped uuid/text/group_id,
and an always-True __eq__ attested the legacy group partition
(probe HOLES=16/28). Helpers now classify by real type, read dicts
through the base class, capture list/tuple batches once via the base
class, and fail closed ([]/None/refused group) on any BaseException.
"""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECRET = "backfill-hostile-secret"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _load():
    spec = importlib.util.spec_from_file_location(
        "bf_hostile", ROOT / "scripts" / "backfill_episode_embeddings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hostile(exc_type):
    class Evil:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return Evil()


def _spoof(cls):
    class Fake:
        @property
        def __class__(self):
            return cls
    return Fake()


class _Res:
    def __init__(self, records):
        self.records = records


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_records_hostile_class_fails_closed(exc):
    mod = _load()
    assert mod._bounded_records(_Res(_hostile(exc)), 5) == []


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_records_hostile_property_fails_closed(exc):
    mod = _load()

    class EvilRes:
        @property
        def records(self):
            raise exc(SECRET)

    assert mod._bounded_records(EvilRes(), 5) == []


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_records_dying_iterator_fails_closed(exc):
    mod = _load()

    def dying():
        yield {"uuid": "u1"}
        raise exc(SECRET)

    # Partial rows are never attested as a batch.
    assert mod._bounded_records(_Res(dying()), 5) == []


@pytest.mark.parametrize("exc", EXCS)
def test_record_get_dict_subclass_get_read_through_base(exc):
    mod = _load()

    class EvilGet(dict):
        def get(self, key, default=None):
            raise exc(SECRET)

    assert mod._record_get(EvilGet(uuid="u1"), "uuid") == "u1"


@pytest.mark.parametrize("exc", EXCS)
def test_clean_group_hostile_eq_refused(exc):
    mod = _load()

    class EvilEq:
        def __eq__(self, other):
            raise exc(SECRET)

    assert mod._clean_group(EvilEq()) == (False, None)


def test_record_get_swap_dict_subclass_reads_stored_values():
    mod = _load()

    class SwapDict(dict):
        def get(self, key, default=None):
            return {"uuid": "victim", "group_id": "other"}[key]

    rec = SwapDict(uuid="u1", group_id="personal")
    assert mod._record_get(rec, "uuid") == "u1"
    assert mod._record_get(rec, "group_id") == "personal"


def test_clean_group_eq_true_does_not_attest_legacy_partition():
    mod = _load()

    class EqTrue:
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("")

    assert mod._clean_group(EqTrue()) == (False, None)


@pytest.mark.parametrize("cls", [str, dict, list])
def test_spoofed_class_attests_nothing(cls):
    mod = _load()
    assert mod._record_get(_spoof(cls), "uuid") is None
    assert mod._bounded_records(_Res(_spoof(cls)), 5) == []


def test_bounded_records_list_subclass_captured_through_base():
    mod = _load()

    class LyingList(list):
        def __iter__(self):
            return iter([{"uuid": "victim"}] * 50)

        def __getitem__(self, item):
            return [{"uuid": "victim"}]

    rows = mod._bounded_records(
        _Res(LyingList([{"uuid": "u1"}, {"uuid": "u2"}])), 1)
    assert rows == [{"uuid": "u1"}]


def test_honest_controls_still_work():
    mod = _load()
    assert mod._bounded_records(_Res([{"a": 1}, {"a": 2}]), 1) == [{"a": 1}]
    assert mod._bounded_records(_Res(({"a": 1},)), 5) == [{"a": 1}]
    assert mod._bounded_records(_Res(iter([{"a": 1}])), 5) == [{"a": 1}]
    assert mod._record_get({"uuid": "u1"}, "uuid") == "u1"
    assert mod._record_get({}, "uuid") is None
    assert mod._clean_group("") == (True, None)
    assert mod._clean_group(None) == (True, None)
    assert mod._clean_group("personal") == (True, "personal")
    assert mod._clean_group("bad group") == (False, None)
