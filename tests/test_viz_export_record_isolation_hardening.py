"""Viz export record isolation + file honesty hardening.

Found 2026-12-15: one hostile driver record (labels __contains__,
rec.get, str subclass, huge-int uuid) raised past the narrow parse try
and lost every good node while skipped_records stayed 0; a mid-stream
iterator error discarded already-read records; hostile driver
property/__bool__ crashed outside any try; _text_or scanned multi-MB
fields whole (5M chars = 0.63s per field); export_to_file overwrote
the last good graph with an empty error payload, wrote it group-
readable, and truncated through a pre-planted hardlinked .tmp.
"""

import json
import os
import stat
import time
from types import SimpleNamespace

import pytest

from visualization.visualization_export import (
    _text_or,
    export_graph_for_vis,
    export_to_file,
    validate_export_path,
)


def _node(uuid, **over):
    rec = {"uuid": uuid, "name": "N", "labels": ["Entity"],
           "group_id": "g", "summary": "s"}
    rec.update(over)
    return rec


class _Driver:
    def __init__(self, nodes, edges=()):
        self.nodes, self.edges, self.calls = nodes, edges, 0

    async def execute_query(self, query, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            records=self.nodes if self.calls == 1 else self.edges)


class _EvilLabels(list):
    def __contains__(self, item):
        raise RuntimeError("boom-labels")


class _EvilGet(dict):
    def get(self, key, default=None):
        raise RuntimeError("boom-get")


class _EvilStr(str):
    def __iter__(self):
        raise RuntimeError("boom-iter")

    def strip(self, *args):
        raise RuntimeError("boom-strip")


@pytest.mark.asyncio
async def test_one_hostile_record_never_loses_good_nodes():
    evil_get = _EvilGet(_node("bad2"))
    driver = _Driver([
        _node("u1"),
        _node("bad1", labels=_EvilLabels(["Entity"])),
        evil_get,
        _node(10**5000),
        _node("u2", name=_EvilStr("kept"), summary=_EvilStr("sum")),
        _node("u3"),
    ])
    data = await export_graph_for_vis(SimpleNamespace(driver=driver), limit=10)
    # bad2's hostile get() is never invoked: stored values are read via
    # the base class, so the honest node is kept, not lost (2026-12-15).
    assert [n["id"] for n in data["nodes"]] == ["u1", "bad2", "u2", "u3"]
    assert data["nodes"][2]["label"] == "kept"
    assert data["skipped_records"] == 2
    assert "error" not in data


@pytest.mark.asyncio
async def test_midstream_iterator_error_keeps_read_records():
    def gen():
        yield _node("u1")
        yield _node("u2")
        raise RuntimeError("boom-midstream")

    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver(gen())), limit=10)
    assert [n["id"] for n in data["nodes"]] == ["u1", "u2"]
    assert data["skipped_records"] == 1
    assert "error" not in data


@pytest.mark.asyncio
async def test_hostile_driver_access_is_no_driver_not_crash():
    class EvilBool:
        def __bool__(self):
            raise RuntimeError("boom-bool")

        async def execute_query(self, query, **kwargs):
            return SimpleNamespace(records=[_node("u1")])

    # __bool__ is never consulted; the driver still works.
    data = await export_graph_for_vis(
        SimpleNamespace(driver=EvilBool()), limit=5)
    assert [n["id"] for n in data["nodes"]] == ["u1"]

    class EvilGraphiti:
        @property
        def driver(self):
            raise RuntimeError("boom-driver-prop")

    data = await export_graph_for_vis(EvilGraphiti(), limit=5)
    assert data["error"] == "No driver"
    assert data["statistics"]["total_nodes"] == 0


@pytest.mark.asyncio
async def test_hostile_edge_is_one_skipped_not_lost_export():
    driver = _Driver(
        [_node("u1")],
        edges=[
            {"source": 10**5000, "target": "u1", "type": "R", "fact": "f"},
            {"source": "u1", "target": "u1",
             "type": _EvilStr("SELF"), "fact": _EvilStr("fact")},
        ],
    )
    data = await export_graph_for_vis(SimpleNamespace(driver=driver), limit=10)
    assert len(data["edges"]) == 1
    assert data["edges"][0]["label"] == "SELF"
    assert data["skipped_records"] == 1
    assert "error" not in data


def test_text_or_bounded_scan_and_speed():
    start = time.monotonic()
    assert _text_or("x" * 5_000_000, "fb") == "x" * 200
    assert _text_or("\u200b" * 5_000_000 + "real", "fb") == "fb"
    assert time.monotonic() - start < 1.0
    # Whitespace runs fold to one space: a double-space label is a
    # twin of the single-space one (2026-12-15 invisible/blank pass).
    assert _text_or("  a  b  ", "fb") == "a b"
    assert _text_or("   ", "fb") == "fb"
    assert _text_or(_EvilStr(" hi "), "fb") == "hi"


@pytest.mark.asyncio
async def test_failed_export_keeps_previous_good_file(tmp_path):
    out = tmp_path / "graph_data.json"
    out.write_text(json.dumps({"nodes": [{"id": "good"}]}), encoding="utf-8")
    data = await export_to_file(SimpleNamespace(driver=None), str(out))
    assert data["error"] == "No driver"
    assert json.loads(out.read_text(encoding="utf-8"))["nodes"][0]["id"] == "good"


@pytest.mark.asyncio
async def test_export_file_private_and_hardlink_tmp_not_truncated(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("PRECIOUS", encoding="utf-8")
    out = tmp_path / "graph_data.json"
    os.link(victim, tmp_path / "graph_data.json.tmp")
    await export_to_file(SimpleNamespace(driver=None), str(out))
    assert victim.read_text(encoding="utf-8") == "PRECIOUS"
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert json.loads(out.read_text(encoding="utf-8"))["error"] == "No driver"


def test_validate_export_path_hostile_inputs_are_value_error(tmp_path):
    class EvilPath(os.PathLike):
        def __fspath__(self):
            raise RuntimeError("boom-fspath")

    class BytesPath(os.PathLike):
        def __fspath__(self):
            return b"/tmp/x.json"

    for bad in (EvilPath(), BytesPath(), "x" * 5000):
        with pytest.raises(ValueError):
            validate_export_path(bad)
    assert validate_export_path(_EvilStr(str(tmp_path / "g.json"))) == (
        tmp_path / "g.json").resolve()
