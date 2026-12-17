"""knowledge/retrieval hostile __class__: classification must not consult it.

Probed 2026-12-17 (HOLES=27/36): a hostile __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped verbatim
through _plain_head, _fold, _exact_id, _snapshot_record, the query gate,
row fields and the driver records container; a spoofed __class__ == str/dict
crashed unbound base-class reads with a raw descriptor TypeError. Fixed by
real-type classification (_real_isinstance) at all 10 sites; honest str/dict
subclasses still pass and are read via the base class.
"""
import asyncio

import pytest

from knowledge import retrieval as kr

SECRET = "SECRET-LEAK-0855"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


class Boom(BaseException):
    pass


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)

    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


@pytest.mark.parametrize("exc", EXCS + [Boom])
def test_plain_head_fold_exact_id_refuse_hostile(exc):
    assert kr._plain_head(_hostile(exc), 10) is None
    assert kr._fold(_hostile(exc)) is None
    assert kr._exact_id(_hostile(exc)) is None


@pytest.mark.parametrize("exc", EXCS + [Boom])
def test_snapshot_refuses_hostile(exc):
    assert kr._snapshot_record(_hostile(exc)) is None


@pytest.mark.parametrize("exc", EXCS + [Boom])
def test_query_gate_clean_type_error(exc):
    with pytest.raises(TypeError) as caught:
        asyncio.run(kr.search_knowledge(object(), _hostile(exc)))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS + [Boom])
def test_row_hostile_fields_do_not_leak(exc):
    row = {"kind": "Entity", "uuid": "u-1", "group_id": None,
           "name": _hostile(exc), "summary": "real summary text",
           "content": None, "source_description": None, "score": 1}
    item, _receipt = kr._row_to_item(
        row, requested_group_id=None, experience_group_id="exp",
        seen_identity={}, seen_uuids=set(), conflicts=set())
    assert item is not None and item["text"] == "real summary text"


@pytest.mark.parametrize("exc", EXCS + [Boom])
def test_hostile_records_container_is_malformed_not_leak(exc):
    class FakeDriver:
        async def execute_query(self, *a, **k):
            class R:
                records = _hostile(exc)
            return R()

    class FakeG:
        driver = FakeDriver()

    assert asyncio.run(kr.search_knowledge(FakeG(), "hello world")) == []


@pytest.mark.parametrize("cls", [str, dict, list])
def test_spoofed_class_attests_nothing(cls):
    assert kr._plain_head(_spoof(cls), 10) is None
    assert kr._fold(_spoof(cls)) is None
    assert kr._snapshot_record(_spoof(cls)) is None


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyDict(dict):
        pass

    assert kr._plain_head(MyStr("abc"), 10) == "abc"
    assert kr._fold(MyStr("Imports")) == "imports"
    assert kr._snapshot_record(MyDict(kind="Entity", uuid="u-1")) == {
        "kind": "Entity", "uuid": "u-1"}
