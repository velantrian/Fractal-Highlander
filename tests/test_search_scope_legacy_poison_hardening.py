"""Search-demo scope/currency + archived legacy import must not poison."""
import subprocess
import sys
from types import SimpleNamespace

import pytest

import queries.search_strategies as ss


def _edge(group="personal", invalid=None, expired=None):
    return SimpleNamespace(source_node_uuid="a", target_node_uuid="b",
                           relationship_type="REL", group_id=group,
                           invalid_at=invalid, expired_at=expired)


def test_current_edges_drops_foreign_invalidated_expired():
    edges = [_edge(), _edge(group="other-user"), _edge(invalid="2026-01-01"),
             _edge(expired="2026-01-01"), SimpleNamespace()]
    kept = ss._current_edges(edges, ["personal", "project"])
    assert kept == [edges[0]]


def test_canonical_group_ids_are_config_namespaces():
    ids = ss._canonical_group_ids()
    assert ids and len(ids) == len(set(ids)) and all(isinstance(i, str) and i for i in ids)


@pytest.mark.asyncio
async def test_search_demo_scoped_and_no_bogus_recipe(monkeypatch, capsys):
    calls = []

    class FakeGraphiti:
        async def search(self, query, **kw):
            calls.append(("search", kw))
            assert "search_recipe" not in kw  # live TypeError before the fix
            return [_edge(), _edge(group="foreign"), _edge(invalid="x")]

        async def search_(self, query, **kw):
            calls.append(("search_", kw))
            return SimpleNamespace(edges=[_edge(group="project"),
                                          _edge(group="foreign")])

    class FakeClient:
        async def ensure_ready(self):
            return FakeGraphiti()

    monkeypatch.setattr(ss, "get_graphiti_client", lambda: FakeClient())
    await ss.test_search_strategies()
    assert len(calls) == 4
    for _kind, kw in calls:
        assert kw["group_ids"] == ss._canonical_group_ids()
        assert kw["search_filter"] is not None
    out = capsys.readouterr().out
    assert "Found 1 relationships" in out  # foreign/invalidated not printed


def test_legacy_import_fails_without_poisoning_graphiti_core():
    code = (
        "import sys\n"
        "try:\n"
        "    import scripts.legacy.new_features_pre_refactor\n"
        "    print('IMPORTED')\n"
        "except ImportError as e:\n"
        "    print('archived' in str(e))\n"
        "print(type(sys.modules.get('graphiti_core')).__name__)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["True", "NoneType"]


def test_legacy_script_run_refuses_cleanly():
    r = subprocess.run(
        [sys.executable, "scripts/legacy/new_features_pre_refactor.py"],
        capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    assert "archived" in (r.stdout + r.stderr)
    assert "Traceback" not in r.stderr
