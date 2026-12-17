"""Bootstrap non-graph categories, wave: result/descriptor objects.

A subprocess.CompletedProcess (the finished-child result, beside the
already-refused Popen), a urllib.request.Request descriptor, a
calendar.Calendar calculator and a difflib.SequenceMatcher attested
as the ready graph (2026-12-16 probe: 4 holes out of 26 stdlib
result/value objects; stat_result/struct_time/UUID/Match/Pattern/
ParseResult/timedelta/datetime/date/Enum/memoryview/slice/property/
weakref/exception/module/code/sqlite3/ConfigParser/email.Message
were already refused, SimpleNamespace control stays legal).
"""
import calendar
import difflib
import subprocess
import types
import urllib.request

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph

NON_GRAPHS = [
    subprocess.CompletedProcess(["x"], 0),
    urllib.request.Request("https://example.invalid/"),
    calendar.Calendar(),
    difflib.SequenceMatcher(None, "a", "b"),
]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_result_descriptor_objects_are_not_a_graph(obj):
    assert _is_not_a_graph(obj) is True


def test_simple_namespace_control_stays_legal():
    assert _is_not_a_graph(types.SimpleNamespace()) is False


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
@pytest.mark.asyncio
async def test_ensure_ready_refuses_non_graph(monkeypatch, obj):
    class _C:
        def ensure_ready(self):
            async def _c():
                return obj
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_ensure_ready_accepts_honest_graph(monkeypatch):
    graph = types.SimpleNamespace(name="real-graph")

    class _C:
        def ensure_ready(self):
            async def _c():
                return graph
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    assert await bootstrap.ensure_graphiti_ready() is graph
