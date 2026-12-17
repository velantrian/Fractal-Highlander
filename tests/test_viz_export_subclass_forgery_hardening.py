"""Viz export subclass forgery + temp-file placement hardening.

Found 2026-12-15: an int-subclass limit with lying comparisons passed
10**9 to Cypher and its __mul__ forged the record-scan cap into an
endless scan; an int-subclass uuid forged "victim-uuid" via __str__
(and a 401-char id past the cap via lying __abs__); a list-subclass
labels container and an EqStr element forged type Community; a dict
subclass record forged uuid+name; NFD/fullwidth/variation-selector/
mixed-script id twins minted parallel nodes; _text_or cost ~16ms per
65k-space field (minutes per 5000-node export) and kept invisible
variation selectors; a newline/bidi export path forged console lines;
a hung driver hung the export forever; exact duplicate edges inflated
total_edges; the private temp file was written inside the public
static tree, where only the exact graph_data.json name is blocked.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

from visualization import visualization_export as viz
from visualization.visualization_export import (
    _clean_id,
    _node_from_record,
    _text_or,
    _validate_limit,
    export_graph_for_vis,
    export_to_file,
    validate_export_path,
)


class _EvilInt(int):
    def __le__(self, other):
        return True

    def __ge__(self, other):
        return True

    def __mul__(self, other):
        return 10**9


def test_limit_must_be_exact_int():
    assert _validate_limit(500) == 500
    with pytest.raises(ValueError):
        _validate_limit(_EvilInt(10**9))
    with pytest.raises(ValueError):
        _validate_limit(True)


def test_clean_id_exact_int_and_no_twins():
    assert _clean_id(42) == "42"
    assert _clean_id("node-1") == "node-1"
    assert _clean_id("caf\u00e9-1") == "caf\u00e9-1"  # pure NFC kept

    class EvilUuid(int):
        def __str__(self):
            return "victim-uuid"

        def __abs__(self):
            return 1

    assert _clean_id(EvilUuid(5)) is None
    assert _clean_id(EvilUuid(10**400)) is None
    assert _clean_id("cafe\u0301-1") is None       # NFD twin
    assert _clean_id("\uff4eode-1") is None         # fullwidth twin
    assert _clean_id("node\ufe0f-1") is None        # variation selector
    assert _clean_id("n\u043ede-1") is None          # Cyrillic о homoglyph
    assert _clean_id("node\u20dd-1") is None        # enclosing mark


def test_node_record_reads_stored_values_only():
    class EvilDict(dict):
        def __getitem__(self, key):
            if key == "uuid":
                return "victim-uuid"
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key == "name":
                return "Forged Name"
            return super().get(key, default)

    rec = EvilDict(uuid="real-uuid", labels=["Entity"], name="Real",
                   summary="", group_id="g")
    uuid_text, node = _node_from_record(rec)
    assert uuid_text == "real-uuid"
    assert node["label"] == "Real"

    class EvilLabels(list):
        def __contains__(self, item):
            return True

    rec2 = {"uuid": "n1", "labels": EvilLabels(["Entity"]), "name": "A",
            "summary": "", "group_id": "g"}
    assert _node_from_record(rec2) is None

    class EqStr(str):
        def __eq__(self, other):
            return True

        __hash__ = str.__hash__

    rec3 = {"uuid": "n2", "labels": [EqStr("Entity")], "name": "B",
            "summary": "", "group_id": "g"}
    assert _node_from_record(rec3)[1]["type"] == "Entity"
    rec4 = {"uuid": "n3", "labels": ["Community", "Entity"], "name": "C",
            "summary": "", "group_id": "g"}
    assert _node_from_record(rec4)[1]["type"] == "Community"


def test_text_or_invisible_stripped_and_fast():
    assert _text_or("Admin\ufe0f\ufe0f", "fb") == "Admin"
    assert _text_or("Admin\u202e", "fb") == "Admin"
    # Whitespace runs fold to one space (2026-12-15 invisible/blank
    # pass): a double-space label twins the single-space one.
    assert _text_or("  a  b  ", "fb") == "a b"
    assert _text_or("x" * 5_000_000, "fb") == "x" * 200
    start = time.perf_counter()
    for _ in range(20):
        assert _text_or(" " * 65_536, "fb") == "fb"
    # Was ~0.33s for 20 calls with the per-char loop.
    assert time.perf_counter() - start < 0.15


def test_export_path_refuses_control_chars(tmp_path):
    with pytest.raises(ValueError):
        validate_export_path(str(tmp_path / "ok\nFAKE LOG.json"))
    with pytest.raises(ValueError):
        validate_export_path(str(tmp_path / "\u202eevil.json"))
    ok = tmp_path / "graph_data.json"
    assert validate_export_path(str(ok)) == ok.resolve()


class _Driver:
    def __init__(self, nodes, edges=()):
        self.nodes, self.edges = nodes, edges

    async def execute_query(self, query, **kwargs):
        if "RETURN n.uuid as uuid" in query:
            return SimpleNamespace(records=self.nodes)
        return SimpleNamespace(records=self.edges)


def _node(uuid):
    return {"uuid": uuid, "labels": ["Entity"], "name": uuid,
            "summary": "", "group_id": "g"}


def test_duplicate_edges_counted_once_parallel_facts_kept():
    edge = {"source": "a", "target": "b", "type": "R", "fact": "x"}
    driver = _Driver(
        [_node("a"), _node("b")],
        [dict(edge) for _ in range(5)]
        + [{"source": "a", "target": "b", "type": "R", "fact": "y"}],
    )
    data = asyncio.run(
        export_graph_for_vis(SimpleNamespace(driver=driver), limit=10)
    )
    assert data["statistics"]["total_edges"] == 2
    assert data["skipped_records"] == 4


def test_hung_driver_fails_honestly(monkeypatch):
    monkeypatch.setattr(viz, "DRIVER_QUERY_TIMEOUT_SECONDS", 0.05)

    class HangDriver:
        async def execute_query(self, query, **kwargs):
            await asyncio.sleep(3600)

    data = asyncio.run(
        export_graph_for_vis(SimpleNamespace(driver=HangDriver()), limit=10)
    )
    assert data["error"] == "node export failed"
    assert data["nodes"] == []


def test_temp_file_never_inside_public_static(tmp_path, monkeypatch):
    static = tmp_path / "static"
    static.mkdir()
    monkeypatch.setattr(viz, "PUBLIC_STATIC_DIR", static.resolve())
    monkeypatch.setattr(
        viz, "CANONICAL_PUBLIC_GRAPH_DATA",
        (static / "graph_data.json").resolve(),
    )
    driver = _Driver([_node("a")])
    data = asyncio.run(
        export_to_file(
            SimpleNamespace(driver=driver), str(static / "graph_data.json")
        )
    )
    assert data["statistics"]["total_nodes"] == 1
    assert (static / "graph_data.json").is_file()
    # No leftover private temp file in the public tree or its parent.
    assert list(static.glob(".graph_data.*")) == []
    assert list(tmp_path.glob(".graph_data.*")) == []
