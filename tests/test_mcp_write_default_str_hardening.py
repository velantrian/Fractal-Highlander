"""MCP _write serialisation must never mask a completed operation.

Probed 2026-12-17 (HOLES=7/12): _write tried raw
``json.dumps(msg, default=str)`` first and caught only
TypeError/ValueError, so a hostile ``__str__``/tzinfo raising
KeyboardInterrupt/SystemExit/a custom BaseException/RuntimeError
(secret in the message) escaped verbatim after the tool operation
had already succeeded -- killing the server or surfacing as a
retryable internal error that duplicates a write. A list/tuple
subclass iterator could also forge the attested contents. _write
now sanitises the envelope first (base-class container reads,
exact JSON shapes, no default=str) while preserving a real int
JSON-RPC id as the same number.
"""
import datetime
import io
import json
import sys

import pytest

from mcp_server import server as mcp

SECRET = "SECRET-LEAK-1035"


class Boom(BaseException):
    pass


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def __str__(self):
        raise self.exc


def _write(monkeypatch, msg, mode="ndjson"):
    buffer = io.BytesIO()

    class Stdout:
        pass

    fake = Stdout()
    fake.buffer = buffer
    monkeypatch.setattr(sys, "stdout", fake)
    monkeypatch.setattr(mcp, "_framing_mode", mode)
    mcp._write(msg)
    raw = buffer.getvalue()
    assert SECRET.encode() not in raw
    if mode == "lsp":
        head, raw = raw.split(b"\r\n\r\n", 1)
        assert int(head.split(b":")[1]) == len(raw)
    return json.loads(raw)


@pytest.mark.parametrize("exc", [
    KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
    RuntimeError(SECRET),
])
def test_hostile_str_value_degrades_to_marker(monkeypatch, exc):
    out = _write(monkeypatch, {"id": 1, "result": Hostile(exc)})
    assert out == {"id": 1, "result": "<unserialisable Hostile>"}


def test_hostile_tzinfo_degrades_to_marker(monkeypatch):
    class BadTZ(datetime.tzinfo):
        def utcoffset(self, dt):
            raise Boom(SECRET)

        def tzname(self, dt):
            raise Boom(SECRET)

        def dst(self, dt):
            raise Boom(SECRET)

    out = _write(monkeypatch, {
        "id": 1,
        "result": datetime.datetime(2026, 1, 1, tzinfo=BadTZ()),
    })
    assert out == {"id": 1, "result": "<unserialisable datetime>"}


def test_container_subclass_overrides_attest_nothing(monkeypatch):
    class HostileDict(dict):
        def keys(self):
            raise Boom(SECRET)

        def items(self):
            raise Boom(SECRET)

    class ForgedList(list):
        def __iter__(self):
            return iter([SECRET])

    class ForgedTuple(tuple):
        def __iter__(self):
            return iter([SECRET])

    out = _write(monkeypatch, {"id": 1, "result": {
        "d": HostileDict(a=1),
        "l": ForgedList(["ok"]),
        "t": ForgedTuple(("ok",)),
    }})
    assert out == {"id": 1, "result": {"d": {"a": 1}, "l": ["ok"],
                                       "t": ["ok"]}}


def test_big_int_id_round_trips_as_number(monkeypatch):
    out = _write(monkeypatch, {"id": 10**30, "result": {"ok": True}},
                 mode="lsp")
    assert out == {"id": 10**30, "result": {"ok": True}}
    assert type(out["id"]) is int


def test_honest_shapes_unchanged(monkeypatch):
    out = _write(monkeypatch, {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "content": [{"type": "text", "text": "ok"}],
            "when": datetime.datetime(
                2026, 1, 1, tzinfo=datetime.timezone.utc),
            "tags": {"only"},
            "ratio": 1.5,
            "missing": None,
        },
    })
    assert out == {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "content": [{"type": "text", "text": "ok"}],
            "when": "2026-01-01T00:00:00+00:00",
            "tags": ["only"],
            "ratio": 1.5,
            "missing": None,
        },
    }
