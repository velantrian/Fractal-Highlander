"""safe_graphiti BaseException source mirror (2026-12-17 probe).

Provider property / iterator / __class__ surfaces were caught only by
except Exception, so hostile KeyboardInterrupt / SystemExit / custom
BaseException / forged CancelledError escaped verbatim with its secret
(28/28 probe surfaces) -- in knowledge.ingest that killed the chunk
after the episode was created but before finalize. Sync surface, no
await point, so no genuine cancellation is swallowed. Fake data only.
"""
import asyncio
import logging
from types import SimpleNamespace as NS

import pytest

from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity

SECRET = "SECRET-XYZ"


class _Boom(BaseException):
    pass


def _excs():
    return [
        KeyboardInterrupt(SECRET),
        SystemExit(SECRET),
        _Boom(SECRET),
        asyncio.CancelledError(SECRET),
    ]


@pytest.mark.parametrize("exc", _excs())
def test_entity_property_baseexception_is_refused(exc, caplog):
    class Ent:
        @property
        def uuid(self):
            raise exc

    with caplog.at_level(logging.DEBUG):
        assert safe_entity(Ent()) is None
    assert SECRET not in caplog.text


@pytest.mark.parametrize("exc", _excs())
def test_edge_property_baseexception_is_refused(exc, caplog):
    class Edge:
        @property
        def source_node_uuid(self):
            raise exc

    with caplog.at_level(logging.DEBUG):
        assert safe_edge(Edge()) is None
    assert SECRET not in caplog.text


@pytest.mark.parametrize("exc", _excs())
def test_results_property_baseexception_degrades(exc, caplog):
    class Res:
        @property
        def extracted_entities(self):
            raise exc

        extracted_edges = []

    class Res2:
        extracted_entities = []

        @property
        def extracted_edges(self):
            raise exc

    with caplog.at_level(logging.DEBUG):
        out = filter_graphiti_results(Res())
        out2 = filter_graphiti_results(Res2())
    assert out["status"] == "DEGRADED_ERROR" and out["errored_entities"] == 1
    assert out2["status"] == "DEGRADED_ERROR" and out2["errored_edges"] == 1
    assert SECRET not in caplog.text


@pytest.mark.parametrize("exc", _excs())
def test_stream_baseexception_degrades_not_escapes(exc):
    class Stream:
        def __iter__(self):
            return self

        def __next__(self):
            raise exc

    class Stream2:
        def __iter__(self):
            raise exc

    out = filter_graphiti_results(
        NS(extracted_entities=Stream(), extracted_edges=[]))
    assert out["status"] == "DEGRADED_ERROR" and out["dropped_entities"] >= 1
    out2 = filter_graphiti_results(
        NS(extracted_entities=[], extracted_edges=Stream2()))
    assert out2["status"] == "DEGRADED_ERROR" and out2["dropped_edges"] >= 1


@pytest.mark.parametrize("exc", _excs())
def test_hostile_entity_in_list_keeps_honest_sibling(exc):
    class Ent:
        uuid = "bad1"

        @property
        def name(self):
            raise exc

    out = filter_graphiti_results(NS(
        extracted_entities=[Ent(), {"uuid": "u1", "name": "A"}],
        extracted_edges=[],
    ))
    assert [e["uuid"] for e in out["entities"]] == ["u1"]
    assert out["status"] == "DEGRADED_ERROR" and out["errored_entities"] == 1
    assert out["dropped_entities"] - out["errored_entities"] >= 0


def test_hostile_class_property_surfaces():
    class EvilClass:
        @property
        def __class__(self):
            raise _Boom(SECRET)

    assert safe_entity(EvilClass()) is None
    assert safe_entity({"uuid": EvilClass(), "name": "A"}) is None
    assert filter_graphiti_results(EvilClass())["status"] == "DEGRADED_ERROR"
    out = filter_graphiti_results(
        NS(extracted_entities=EvilClass(), extracted_edges=[]))
    assert out["status"] == "DEGRADED_ERROR"


def test_honest_controls_still_pass():
    assert safe_entity({"uuid": "u1", "name": "A"})["uuid"] == "u1"
    out = filter_graphiti_results(NS(
        extracted_entities=[{"uuid": "u1", "name": "A"}],
        extracted_edges=[{
            "source_node_uuid": "u1", "target_node_uuid": "u2",
            "relationship_type": "R", "fact": "f",
        }],
    ))
    assert out["status"] == "OK" and len(out["entities"]) == 1
    assert len(out["edges"]) == 1
