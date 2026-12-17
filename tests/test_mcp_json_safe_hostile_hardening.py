"""MCP result serialisation must never mask a completed operation.

Probed 2026-12-17 (HOLES=10/11): _json_safe called str(key) unguarded
for non-str dict keys and guarded the fallback str(value) only against
Exception, so a hostile __str__ raising KeyboardInterrupt/SystemExit/a
custom BaseException (secret in the message) escaped verbatim after
the tool operation had already succeeded -- killing the server or
surfacing as a retryable internal error that duplicates a write. A
>4300-digit int key/value raised ValueError from str(), and a hostile
tzinfo escaped through datetime/time isoformat. All degrade to an
explicit marker now; honest shapes keep their previous spelling.
"""
import datetime
import decimal
import json
import uuid

from mcp_server.server import _dumps_safe

SECRET = "SECRET-LEAK-1020"


class Boom(BaseException):
    pass


def _hostile(exc):
    class H:
        def __str__(self):
            raise exc

    return H()


def test_hostile_str_key_degrades_to_marker():
    for exc in (KeyboardInterrupt(SECRET), SystemExit(SECRET),
                Boom(SECRET), RuntimeError(SECRET)):
        out = _dumps_safe({_hostile(exc): 1})
        assert SECRET not in out
        assert json.loads(out) == {"<unserialisable H>": 1}


def test_hostile_str_value_degrades_to_marker():
    for exc in (KeyboardInterrupt(SECRET), SystemExit(SECRET),
                Boom(SECRET)):
        out = _dumps_safe({"a": _hostile(exc)})
        assert SECRET not in out
        assert json.loads(out) == {"a": "<unserialisable H>"}


def test_huge_int_key_and_value_do_not_raise():
    out = _dumps_safe({10**5000: 10**5000})
    parsed = json.loads(out)
    (key, value), = parsed.items()
    assert key.startswith("<int: ") and value.startswith("<int: ")


def test_hostile_tzinfo_degrades_to_marker():
    class BadTZ(datetime.tzinfo):
        def utcoffset(self, dt):
            raise Boom(SECRET)

        def tzname(self, dt):
            raise Boom(SECRET)

        def dst(self, dt):
            raise Boom(SECRET)

    out = _dumps_safe({
        "dt": datetime.datetime(2026, 1, 1, tzinfo=BadTZ()),
        "t": datetime.time(1, 2, tzinfo=BadTZ()),
    })
    assert SECRET not in out
    assert json.loads(out) == {
        "dt": "<unserialisable datetime>",
        "t": "<unserialisable time>",
    }


def test_honest_shapes_unchanged():
    uid = uuid.UUID(int=7)
    out = _dumps_safe({
        "a": [1, "x", None, True, 10**30],
        5: "intkey",
        True: "boolkey",
        None: "nonekey",
        1.5: "floatkey",
        "t": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        "u": uid,
        "d": decimal.Decimal("1.25"),
        "b": b"bytes",
    })
    parsed = json.loads(out)
    assert parsed["a"] == [1, "x", None, True, str(10**30)]
    assert parsed["5"] == "intkey"
    assert parsed["True"] == "boolkey"
    assert parsed["None"] == "nonekey"
    assert parsed["1.5"] == "floatkey"
    assert parsed["t"] == "2026-01-01T00:00:00+00:00"
    assert parsed["u"] == str(uid)
    assert parsed["d"] == "1.25"
    assert parsed["b"] == "bytes"
