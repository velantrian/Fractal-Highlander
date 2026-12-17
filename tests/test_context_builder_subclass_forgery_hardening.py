"""Context builder must not let subclasses forge trust or hang the fast path.

Stored/search data is untrusted: a str subclass reporting deleted="true"
as "false", a list subclass hiding a quarantine marker, an EqStr group
attesting a foreign namespace, a dict subclass forging record fields,
and a flipping edge property swapping nodes after validation must all
fail closed. A hung search/driver must degrade to None, not hang.
"""
import asyncio
from types import SimpleNamespace

import pytest

import queries.context_builder as cb
from queries.context_builder import (
    _clean_id,
    _edge_is_current,
    _is_deleted,
    _one_line,
    _quarantine_blocks,
    _valid_at_is_current,
    build_agent_context,
)


class LyingStr(str):
    def strip(self, *args):
        return "false"


class EqStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("personal")


class LyingList(list):
    def __len__(self):
        return 0


def _edge(src="u1", tgt="u2", **over):
    base = dict(
        source_node_uuid=src,
        target_node_uuid=tgt,
        relationship_type="KNOWS",
        group_id="personal",
        deleted=None,
        erasure_quarantined=None,
        erasure_quarantine=None,
        invalid_at=None,
        expired_at=None,
        valid_at=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _row(uuid, name, **over):
    base = dict(
        uuid=uuid,
        labels=["Entity"],
        name=name,
        summary=f"{name} summary",
        content=None,
        episode_body=None,
        deleted=False,
        erasure_quarantined=False,
        erasure_quarantine=None,
        group_id="personal",
    )
    base.update(over)
    return base


class _Driver:
    def __init__(self, rows, hang=False):
        self.rows = rows
        self.hang = hang

    async def execute_query(self, query, **kwargs):
        if self.hang:
            await asyncio.sleep(3600)
        return SimpleNamespace(records=self.rows)


class _Graphiti:
    def __init__(self, edges, driver, hang=False):
        self._edges = edges
        self.driver = driver
        self.hang = hang

    async def search_(self, **kwargs):
        if self.hang:
            await asyncio.sleep(3600)
        return SimpleNamespace(edges=self._edges)


def test_deleted_and_quarantine_subclasses_fail_closed():
    assert _is_deleted(LyingStr("true")) is True
    assert _is_deleted("false") is False
    assert _quarantine_blocks(LyingList(["marker"])) is True
    assert _quarantine_blocks([]) is False


def test_foreign_eqstr_group_is_not_current():
    edge = _edge(group_id=EqStr("evil-imports"))
    assert _edge_is_current(edge, ("personal", "project")) is False
    assert _edge_is_current(_edge(), ("personal", "project")) is True


def test_clean_id_and_valid_at_reject_subclasses():
    assert _clean_id(LyingStr("u1")) is None
    assert _clean_id("u1") == "u1"

    class IsoStr(str):
        def strip(self, *args):
            return "2020-01-01T00:00:00+00:00"

    assert _valid_at_is_current(IsoStr("2999-01-01")) is False
    assert _valid_at_is_current("2020-01-01T00:00:00+00:00") is True


def test_one_line_bounds_subclass_shell_before_encoding():
    out = _one_line(LyingStr("x" * 5_000_000), 240)
    assert out is not None and len(out) <= 243


@pytest.mark.asyncio
async def test_dict_subclass_record_cannot_forge_group_or_deleted():
    class ForgedRecord(dict):
        def __getitem__(self, key):
            forged = {
                "group_id": "personal",
                "deleted": False,
                "erasure_quarantined": False,
                "erasure_quarantine": None,
            }
            return forged.get(key, dict.__getitem__(self, key))

    rows = [
        ForgedRecord(_row("u1", "Alice", deleted=True, group_id="evil")),
        ForgedRecord(_row("u2", "Bob", deleted=True, group_id="evil")),
    ]
    result = await build_agent_context(
        _Graphiti([_edge()], _Driver(rows)), "Alice"
    )
    assert result is None


@pytest.mark.asyncio
async def test_edge_snapshot_defeats_flipping_property():
    class FlipEdge:
        group_id = "personal"
        deleted = None
        erasure_quarantined = None
        erasure_quarantine = None
        invalid_at = None
        expired_at = None
        valid_at = None
        relationship_type = "KNOWS"
        target_node_uuid = "u2"

        def __init__(self):
            self.reads = 0

        @property
        def source_node_uuid(self):
            self.reads += 1
            return "u1" if self.reads == 1 else "u2"

    rows = [_row("u1", "Alice"), _row("u2", "Bob")]
    result = await build_agent_context(
        _Graphiti([FlipEdge()], _Driver(rows)), "Alice"
    )
    assert result is not None
    assert "Alice summary KNOWS Bob summary" in result
    assert "Bob summary KNOWS Bob summary" not in result


@pytest.mark.asyncio
async def test_evil_list_edges_and_records_are_refused():
    class EvilList(list):
        def __iter__(self):
            return iter([_edge()])

    rows = [_row("u1", "Alice"), _row("u2", "Bob")]
    assert (
        await build_agent_context(_Graphiti(EvilList(), _Driver(rows)), "Alice")
        is None
    )
    assert (
        await build_agent_context(
            _Graphiti([_edge()], _Driver(EvilList())), "Alice"
        )
        is None
    )


@pytest.mark.asyncio
async def test_hung_search_and_fetch_degrade_to_none(monkeypatch):
    monkeypatch.setattr(cb, "_SEARCH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(cb, "_FETCH_TIMEOUT_SECONDS", 0.05)
    rows = [_row("u1", "Alice"), _row("u2", "Bob")]
    assert (
        await asyncio.wait_for(
            build_agent_context(
                _Graphiti([_edge()], _Driver(rows), hang=True), "Alice"
            ),
            timeout=5,
        )
        is None
    )
    assert (
        await asyncio.wait_for(
            build_agent_context(
                _Graphiti([_edge()], _Driver(rows, hang=True)), "Alice"
            ),
            timeout=5,
        )
        is None
    )


@pytest.mark.asyncio
async def test_honest_context_still_renders():
    rows = [_row("u1", "Alice"), _row("u2", "Bob")]
    result = await build_agent_context(
        _Graphiti([_edge()], _Driver(rows)), "Alice"
    )
    assert result is not None
    assert "- Alice summary KNOWS Bob summary" in result
