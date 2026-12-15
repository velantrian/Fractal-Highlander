"""Knowledge-ingest bounds: endless driver records, vector/text caps,
unbounded error echo and dirty-identity downgrades must fail closed."""
import asyncio
import itertools
from types import SimpleNamespace

import pytest

from knowledge import ingest as I


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records
        self.calls = []

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def _endless():
    return ({"uuid": f"u{i}", "confirmed": True} for i in range(10**9))


def test_endless_records_never_hang_or_attest():
    # _resolve/link_user iterated result.records unbounded: an endless
    # iterable hung in a sync loop no timeout could interrupt.
    with pytest.raises(RuntimeError):
        asyncio.run(I._resolve_episode_uuid(_Graphiti(_endless()), content="x"))
    with pytest.raises(RuntimeError):
        asyncio.run(I.link_user(_Graphiti(_endless()), "fp", "user"))
    with pytest.raises(I.UnconfirmedEpisodeIdentity):
        asyncio.run(I.episode_exists(_Graphiti(_endless()), "fp", "content"))
    assert asyncio.run(I.find_similar_episode(_Graphiti(_endless()), [0.1])) == "u0"
    # An empty generator is truthy: metadata update attested "updated"
    # for an episode that matched nothing.
    with pytest.raises(LookupError):
        asyncio.run(I.update_episode_metadata(_Graphiti(iter(())), "u1", {"summarized": True}))
    out = asyncio.run(I.link_user_to_person_entity(_Graphiti(iter(())), "user", "Name"))
    assert out["status"] == "not_found"
    out = asyncio.run(I.link_user_to_person_entity(_Graphiti(_endless()), "user", "Name"))
    assert out["status"] == "ambiguous"
    # records=None / non-iterable is empty, never a raw TypeError.
    assert asyncio.run(I.episode_exists(_Graphiti(None), "fp", "content")) is False
    with pytest.raises(LookupError):
        asyncio.run(I._resolve_episode_uuid(_Graphiti(42), content="x"))


def test_vector_dimension_and_huge_int_fail_closed():
    assert I._validate_vector([1, 0.5]) == [1.0, 0.5]
    with pytest.raises(ValueError):
        I._validate_vector([0.1] * (I._MAX_VECTOR_DIM + 1))
    with pytest.raises(ValueError):  # was raw OverflowError
        I._validate_vector([10**400])
    g = _Graphiti([{"uuid": "u1"}])
    with pytest.raises(ValueError):
        asyncio.run(I.set_embedding(g, None, [0.1] * 500_000, episode_uuid="u1"))
    assert g.driver.calls == []


def test_optional_label_never_runs_foreign_eq():
    class TruthyEq:
        def __eq__(self, other):
            return True

        __hash__ = object.__hash__

    class RaisingEq:
        def __eq__(self, other):
            raise RuntimeError("boom")

        __hash__ = object.__hash__

    # A truthy-eq object silently became "absent"; a raising one escaped raw.
    for dirty in (TruthyEq(), RaisingEq(), 0, False, []):
        with pytest.raises(ValueError):
            I._clean_optional_label(dirty, "user_id")
    assert I._clean_optional_label(None, "user_id") is None
    assert I._clean_optional_label("", "user_id") is None
    assert I._clean_optional_label(" user ", "user_id") == "user"


def test_metadata_error_echo_and_turn_bounds():
    g = _Graphiti([{"uuid": "u1"}])
    meta = {f"evil{i}\nFORGED": 1 for i in range(5000)}
    with pytest.raises(ValueError) as exc:
        asyncio.run(I.update_episode_metadata(g, "u1", meta))
    assert len(str(exc.value)) < 100 and "FORGED" not in str(exc.value)
    for bad in ({"covers_turns": "9" * 5000 + "-1"},
                {"covers_turns": "1-99999999999"},
                {"turn_index": 10**100},
                {"summarized_turns": ["x"] * 200_000}):
        with pytest.raises(ValueError):
            asyncio.run(I.update_episode_metadata(g, "u1", bad))
    assert g.driver.calls == []
    out = asyncio.run(I.update_episode_metadata(
        g, "u1", {"turn_index": 3, "covers_turns": "1-10", "summarized_turns": ["a"]}))
    assert out["status"] == "updated"


def test_ingest_boundary_caps_before_any_write():
    g = _Graphiti([])
    with pytest.raises(ValueError):
        asyncio.run(I.ingest_text_document(g, "x" * (I._MAX_TEXT_CHARS + 1)))
    receipt = SimpleNamespace(
        receipt_id="r1", source_ids=[f"s{i}" for i in range(I._MAX_RECEIPT_SOURCES + 1)])
    with pytest.raises(ValueError):
        asyncio.run(I.ingest_text_document(g, "hello", read_receipt=receipt))
    assert g.driver.calls == []


def test_explicit_memory_type_is_validated_not_replaced():
    g = _Graphiti([])
    for bad in ("", False, 123, "personal\u202e"):
        with pytest.raises(ValueError):
            asyncio.run(I.remember_text(g, "hello world", memory_type=bad))
    assert g.driver.calls == []
