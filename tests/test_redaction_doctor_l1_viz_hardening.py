"""CX/CY/DA/DB hardening (2026-12-15): redaction leaks, doctor deep flag,
L1 hours bounds, visualization export malformed records."""

import json
import math
from types import SimpleNamespace

import pytest

from core.memory_doctor import collect_memory_status
from experience.redaction import redact_text, redact_value
from layers.l1_consolidation import get_l1_context
from visualization.visualization_export import (
    export_graph_for_vis,
    export_to_file,
    validate_export_path,
)


# --- CX: experience/redaction -------------------------------------------

@pytest.mark.parametrize(
    "text,secret",
    [
        ("password: hunter2secret", "hunter2secret"),
        ("api_key: sk-colonsecret", "sk-colonsecret"),
        ('{"api_key": "sk-jsonsecret"}', "sk-jsonsecret"),
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Authorization: Token toksecret", "toksecret"),
        ("Bearer abc12345token", "abc12345token"),
        ("API_KEY='two words secret'", "two words secret"),
        ('secret = "quoted secret value"', "quoted secret value"),
        ("client_secret=cs-value", "cs-value"),
        ("x-api-key: xk-value", "xk-value"),
        ("https://x.test/?api_key=urlsecret&ok=1", "urlsecret"),
    ],
)
def test_redact_text_covers_colon_json_basic_and_quoted_forms(text, secret):
    assert secret not in redact_text(text)
    assert "[REDACTED]" in redact_text(text)


def test_redact_text_keeps_prose_and_safe_assignments():
    text = "bearer of news, safe=value, token_count=450, secretary: Anna"
    assert redact_text(text) == text


def test_redact_value_sensitive_key_suffixes():
    value = {
        "client_secret": "a",
        "x-api-key": "b",
        "auth_token": "c",
        "nested": {"db_password": "d", "token_count": 450, "secretary": "Anna"},
    }
    redacted = redact_value(value)
    assert redacted["client_secret"] == "[REDACTED]"
    assert redacted["x-api-key"] == "[REDACTED]"
    assert redacted["auth_token"] == "[REDACTED]"
    assert redacted["nested"]["db_password"] == "[REDACTED]"
    assert redacted["nested"]["token_count"] == 450
    assert redacted["nested"]["secretary"] == "Anna"


def test_redact_value_sets_bytes_cycles_depth_and_nonfinite():
    # Type-preserving: downstream JSON still fails closed on set/bytes,
    # but the secret itself is gone even from a hash preimage.
    assert redact_value({"s": {"TOKEN=setsecret"}}) == {"s": {"TOKEN=[REDACTED]"}}
    assert redact_value({"b": b"TOKEN=bytesecret"}) == {"b": b"TOKEN=[REDACTED]"}
    cycle = {"name": "x"}
    cycle["self"] = cycle
    assert redact_value(cycle) == {"name": "x", "self": "[CYCLE]"}
    deep = current = {}
    for _ in range(200):
        current["n"] = {}
        current = current["n"]
    assert "[TOO_DEEP]" in json.dumps(redact_value(deep))
    assert redact_value({"a": math.nan, "b": math.inf, "c": 1.5}) == {
        "a": None,
        "b": None,
        "c": 1.5,
    }
    # Shared (non-cyclic) substructure is redacted at every occurrence.
    shared = {"token": "sharedsecret"}
    assert redact_value({"a": shared, "b": shared}) == {
        "a": {"token": "[REDACTED]"},
        "b": {"token": "[REDACTED]"},
    }


def test_redact_text_rejects_non_string():
    with pytest.raises(TypeError):
        redact_text(123)


# --- CY: core/memory_doctor ----------------------------------------------

class _DoctorDriver:
    async def execute_query(self, query, **kwargs):
        return SimpleNamespace(records=[{"ok": 1}])


@pytest.mark.asyncio
@pytest.mark.parametrize("deep", ["false", "true", 1, 0, None])
async def test_doctor_deep_must_be_a_real_bool(deep):
    graphiti = SimpleNamespace(driver=_DoctorDriver())
    with pytest.raises(ValueError, match="deep must be a bool"):
        await collect_memory_status(graphiti, deep=deep)


# --- DA: layers/l1_consolidation ------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hours", [math.nan, math.inf, -math.inf, True, "24", None, 0, -5, 10**9]
)
async def test_l1_rejects_garbage_hours_back(hours):
    with pytest.raises(ValueError, match="hours_back"):
        await get_l1_context(SimpleNamespace(), "ctx", hours_back=hours)


@pytest.mark.asyncio
async def test_l1_skips_malformed_episodes(monkeypatch):
    import layers.l1_consolidation as l1
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    episodes = [
        {"created_at": now, "content": 123, "name": ["x"]},
        "not-a-dict",
        {"created_at": now, "content": "  real   episode  text "},
        {"created_at": "garbage", "content": "undated"},
    ]

    class FakeOps:
        def __init__(self, graphiti, user_id):
            pass

        async def search_memory(self, query, **kwargs):
            return SimpleNamespace(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "user-1")
    text = await get_l1_context(SimpleNamespace(), "ctx", hours_back=24)
    assert "real episode text" in text
    assert "undated" not in text


# --- DB: visualization/visualization_export -------------------------------

class _VizDriver:
    def __init__(self, node_records, edge_records=None):
        self.node_records = node_records
        self.edge_records = edge_records or []
        self.calls = []

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        if "-[r]->" in query:
            return SimpleNamespace(records=self.edge_records)
        return SimpleNamespace(records=self.node_records)


def _node(uuid, **overrides):
    record = {
        "uuid": uuid,
        "name": f"Node {uuid}",
        "labels": ["Entity"],
        "group_id": "knowledge",
        "summary": "s",
    }
    record.update(overrides)
    return record


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [math.nan, math.inf, True, "5", 0, -1, 10**9])
async def test_viz_rejects_garbage_limit(limit):
    graphiti = SimpleNamespace(driver=_VizDriver([]))
    with pytest.raises(ValueError, match="limit"):
        await export_graph_for_vis(graphiti, limit=limit)


@pytest.mark.asyncio
async def test_viz_malformed_record_does_not_truncate_export():
    driver = _VizDriver(
        [
            _node("u1"),
            _node("u2", labels=None, name=123, group_id=math.nan, summary={"x": 1}),
            _node("u3"),
            _node(None),
            "garbage",
        ],
        edge_records=[
            {"source": "u1", "target": "u3", "type": "R", "fact": "f"},
            {"source": "u1", "target": "ghost", "type": "R", "fact": "dangling"},
            {"broken": True},
        ],
    )
    data = await export_graph_for_vis(SimpleNamespace(driver=driver), limit=10)
    assert [n["id"] for n in data["nodes"]] == ["u1", "u3"]
    assert data["statistics"]["total_nodes"] == 2
    assert data["statistics"]["total_edges"] == 1
    assert data["skipped_records"] == 5
    json.dumps(data, allow_nan=False)  # export is strict JSON


@pytest.mark.asyncio
async def test_viz_no_driver_still_has_statistics_and_file_export_works(tmp_path):
    graphiti = SimpleNamespace(driver=None)
    data = await export_graph_for_vis(graphiti)
    assert data["error"] == "No driver"
    assert data["statistics"]["total_nodes"] == 0
    out = tmp_path / "graph_data.json"
    await export_to_file(graphiti, str(out))
    assert json.loads(out.read_text(encoding="utf-8"))["error"] == "No driver"


@pytest.mark.parametrize("filename", ["", "   ", 123, None, "a\x00b"])
def test_viz_rejects_garbage_export_path(filename):
    with pytest.raises(ValueError):
        validate_export_path(filename)
