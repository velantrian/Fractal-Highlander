"""Bootstrap non-graph categories, wave: archive/codec/parser objects.

Archive handles (ZipFile beside the already-refused ZipInfo, TarFile),
csv writers (beside the already-refused reader/DictReader), a scheduler,
a TemporaryDirectory, incremental codecs, a CookieJar, an ElementTree
(beside the already-refused Element), an HTMLParser, a decimal Context
and a NormalDist attested as the ready graph (2026-12-16 probe: 12
holes out of 24 stdlib objects; sqlite3/gzip/bz2/lzma/ConfigParser/
DictReader/email.Message/Element/UserDict/UserList/UserString/
WeakKeyDictionary were already refused, SimpleNamespace control stays
legal).
"""
import codecs
import csv
import decimal
import html.parser
import http.cookiejar
import io
import sched
import statistics
import tarfile
import tempfile
import time
import types
import xml.etree.ElementTree as ET
import zipfile

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph

NON_GRAPHS = [
    zipfile.ZipFile(io.BytesIO(), "w"),
    tarfile.open(fileobj=io.BytesIO(), mode="w"),
    csv.writer(io.StringIO()),
    csv.DictWriter(io.StringIO(), ["a"]),
    sched.scheduler(time.time, time.sleep),
    tempfile.TemporaryDirectory(),
    codecs.getincrementalencoder("utf-8")(),
    codecs.getincrementaldecoder("utf-8")(),
    http.cookiejar.CookieJar(),
    ET.ElementTree(ET.Element("x")),
    html.parser.HTMLParser(),
    decimal.Context(),
    statistics.NormalDist(),
]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_archive_codec_parser_objects_are_not_a_graph(obj):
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
