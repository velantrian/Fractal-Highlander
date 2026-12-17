"""knowledge/ingest hostile __class__/spoof hardening (2026-12-17).

isinstance() consulted a hostile __class__ property: BaseException
+secret leaked verbatim through every raw site, a fake str reached
the driver as episode content, a fake source_description routed as
"personal", a float subclass with a lying __float__ passed the
threshold gate, and math.isfinite(10**400) raised raw OverflowError.
Probe: hidden_files/knowledge-ingest-hostile-isinstance-probe-2026-12-17-0912.py
HOLES=42/53 -> 0/53 x2.
"""
import asyncio

import pytest

from knowledge import ingest as I

SECRET = "SECRET-INGEST-0912"


class _Raising:
    def __init__(self, exc):
        self._exc = exc

    @property
    def __class__(self):  # noqa: N807
        raise self._exc


class _SpoofStr:
    @property
    def __class__(self):  # noqa: N807
        return str

    def __bool__(self):
        return True

    def strip(self, *a):
        return "swapped-personal"

    def lower(self):
        return "personal"

    def encode(self, *a, **k):
        return b"swapped"


class _EvilStr(str):
    def strip(self, *a):
        return "swapped-personal"

    def lower(self):
        return "personal swapped"

    def encode(self, *a, **k):
        return b"swapped"


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=()):
        self.calls = []
        self._records = records

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return _Result(list(self._records))


class _Graphiti:
    def __init__(self, records=()):
        self.driver = _Driver(records)


def _raising(kind):
    return _Raising({"runtime": RuntimeError(SECRET),
                     "kbd": KeyboardInterrupt(SECRET),
                     "exit": SystemExit(SECRET)}[kind])


RAISING = ["runtime", "kbd", "exit"]


@pytest.mark.parametrize("exc", RAISING)
def test_infer_memory_type_hostile_class(exc):
    with pytest.raises(TypeError):
        I._infer_memory_type(_raising(exc))
    with pytest.raises(TypeError):
        I._infer_memory_type("hello", _raising(exc))


def test_infer_memory_type_spoof_and_subclass_refused():
    with pytest.raises(TypeError):
        I._infer_memory_type(_SpoofStr())
    with pytest.raises(TypeError):
        I._infer_memory_type(_EvilStr("hello"))
    with pytest.raises(TypeError):
        I._infer_memory_type("hello", _SpoofStr())
    assert I._infer_memory_type("hello world") == "knowledge"
    assert I._infer_memory_type("hello", "personal") == "personal"


@pytest.mark.parametrize("exc", RAISING)
def test_episode_exists_hostile_class_never_reaches_driver(exc):
    g = _Graphiti()
    with pytest.raises(ValueError):
        asyncio.run(I.episode_exists(g, "fp1", _raising(exc)))
    with pytest.raises(ValueError):
        asyncio.run(I.episode_exists(g, "fp1", "hello",
                                     origin_class=_raising(exc)))
    assert g.driver.calls == []


def test_episode_exists_spoof_content_and_origin_refused():
    g = _Graphiti()
    with pytest.raises(ValueError):
        asyncio.run(I.episode_exists(g, "fp1", _SpoofStr()))
    with pytest.raises(ValueError):
        asyncio.run(I.episode_exists(g, "fp1", _EvilStr("hello")))
    with pytest.raises(ValueError):
        asyncio.run(I.episode_exists(g, "fp1", "hello",
                                     origin_class=_EvilStr("owner")))
    assert g.driver.calls == []
    assert asyncio.run(I.episode_exists(g, "fp1", "hello")) is False
    assert len(g.driver.calls) == 1


@pytest.mark.parametrize("exc", RAISING)
def test_resolve_and_remember_and_ingest_hostile_class(exc):
    g = _Graphiti()
    with pytest.raises(ValueError):
        asyncio.run(I._resolve_episode_uuid(g, content=_raising(exc)))
    with pytest.raises(TypeError):
        asyncio.run(I.remember_text(g, _raising(exc)))
    with pytest.raises(TypeError):
        asyncio.run(I.ingest_text_document(g, _raising(exc)))
    with pytest.raises(ValueError):
        asyncio.run(I.ingest_text_document(g, "hello world",
                                           origin_class=_raising(exc)))
    assert g.driver.calls == []


def test_ingest_spoof_text_refused_before_any_work():
    g = _Graphiti()
    with pytest.raises(TypeError):
        asyncio.run(I.ingest_text_document(g, _SpoofStr()))
    with pytest.raises(TypeError):
        asyncio.run(I.ingest_text_document(g, _EvilStr("hello world")))
    with pytest.raises(TypeError):
        asyncio.run(I.remember_text(g, _SpoofStr()))
    assert g.driver.calls == []


class _SpoofFloat:
    @property
    def __class__(self):  # noqa: N807
        return float

    def __float__(self):
        return 0.5


class _EvilFloat(float):
    def __float__(self):
        raise RuntimeError(SECRET)


@pytest.mark.parametrize("make", [lambda: _SpoofFloat(),
                                  lambda: _EvilFloat(0.5),
                                  lambda: 10 ** 400, lambda: True,
                                  lambda: float("nan"),
                                  lambda: float("inf"),
                                  lambda: -2, lambda: 2])
def test_find_similar_threshold_exact_numeric(make):
    threshold = make()
    g = _Graphiti()
    with pytest.raises(ValueError):
        asyncio.run(I.find_similar_episode(g, [0.1], threshold=threshold))
    assert g.driver.calls == []


def test_find_similar_honest_thresholds():
    g = _Graphiti()
    assert asyncio.run(I.find_similar_episode(g, [0.1], threshold=0.5)) is None
    assert asyncio.run(I.find_similar_episode(g, [0.1], threshold=1)) is None
    assert asyncio.run(I.find_similar_episode(g, [0.1], threshold=-1)) is None


class _Receipt:
    def __init__(self, sources):
        self.receipt_id = "rcpt1"
        self.source_ids = sources


class _SpoofList:
    @property
    def __class__(self):  # noqa: N807
        return list

    def __len__(self):
        return 1

    def __iter__(self):
        return iter(["src1"])


class _EvilList(list):
    def __len__(self):
        return 1

    def __iter__(self):
        raise RuntimeError(SECRET)


@pytest.mark.parametrize("make", [lambda: _SpoofList(),
                                  lambda: _EvilList(["src1"]),
                                  lambda: _raising("kbd"),
                                  lambda: "src1", lambda: {"src1": 1}])
def test_ingest_receipt_sources_exact_container(make):
    sources = make()
    g = _Graphiti()
    with pytest.raises(ValueError):
        asyncio.run(I.ingest_text_document(g, "hello world",
                                           read_receipt=_Receipt(sources)))
    assert g.driver.calls == []


def test_ingest_receipt_hostile_property_fails_closed():
    class HostileReceipt:
        @property
        def receipt_id(self):
            raise KeyboardInterrupt(SECRET)

        source_ids = ["src1"]

    g = _Graphiti()
    with pytest.raises(ValueError):
        asyncio.run(I.ingest_text_document(g, "hello world",
                                           read_receipt=HostileReceipt()))
    assert g.driver.calls == []


def test_bounded_records_hostile_result_fails_closed():
    class HostileRecords:
        @property
        def records(self):
            raise KeyboardInterrupt(SECRET)

    class HostileIter:
        @property
        def records(self):
            class It:
                def __iter__(self):
                    raise SystemExit(SECRET)
            return It()

    assert I._bounded_records(HostileRecords()) == []
    assert I._bounded_records(HostileIter()) == []
    assert I._bounded_records(_Result([1, 2, 3, 4])) == [1, 2, 3]


def test_hostile_record_getitem_attests_nothing():
    class HostileRecord:
        def __getitem__(self, key):
            raise SystemExit(SECRET)

    g = _Graphiti(records=[HostileRecord()])
    with pytest.raises(I.UnconfirmedEpisodeIdentity):
        asyncio.run(I.episode_exists(g, "fp1", "hello"))
    g = _Graphiti(records=[HostileRecord()])
    assert asyncio.run(I.find_similar_episode(g, [0.1])) is None


def test_real_isinstance_classifies_by_real_type():
    class EvilDict(dict):
        def get(self, *a, **k):
            return "swapped-uuid"

    assert I._real_isinstance(EvilDict(uuid="u1"), dict) is True
    assert dict.get(EvilDict(uuid="u1"), "uuid") == "u1"
    assert I._real_isinstance(_SpoofStr(), str) is False
    assert I._real_isinstance(_Raising(KeyboardInterrupt(SECRET)), str) is False
