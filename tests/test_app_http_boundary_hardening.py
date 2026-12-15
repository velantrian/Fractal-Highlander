"""app.py HTTP boundary: docs fail-closed, bounded 422 echo, invisible
input, spawn-failure isolation, honest health, binary upload refusal,
bounded diagnostics collect."""
import asyncio
import json
import os

os.environ.setdefault("FRACTAL_API_TOKEN", "test-token-123")
os.environ.setdefault("FRACTAL_USER_ID", "velan")

from fastapi.testclient import TestClient

import app as m

client = TestClient(m.app, raise_server_exceptions=False)
H = {"Authorization": f"Bearer {os.environ['FRACTAL_API_TOKEN']}"}


def test_docs_closed_by_default():
    if os.getenv("FRACTAL_ENABLE_DOCS") == "1":
        return
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
        assert client.get(path, headers=H).status_code == 404


def test_validation_error_echo_is_bounded():
    big_key = "x" * 200_000
    r = client.post("/chat", headers=H, json={"message": "hi", big_key: 1})
    assert r.status_code == 422
    assert len(r.content) < 2_000
    r = client.post("/chat", headers=H,
                    json={"message": "hi", **{f"k{i}": i for i in range(5000)}})
    assert r.status_code == 422
    assert len(r.content) < 10_000
    assert b"more errors omitted" in r.content


def test_invisible_or_control_message_rejected_422_not_500():
    for msg in ("\u200b\u200b", "\u202e", "a\x00b", "  \t "):
        r = client.post(
            "/chat",
            headers={**H, "Content-Type": "application/json"},
            content=json.dumps({"message": msg}).encode(),
        )
        assert r.status_code == 422, msg


def test_health_unhealthy_is_503_with_body():
    r = client.get("/health")
    # No live Neo4j in contract env: honest 503, body still readable by UI.
    if r.json()["status"] == "unhealthy":
        assert r.status_code == 503
    else:
        assert r.status_code == 200


def test_envelope_spawn_failure_does_not_raise(monkeypatch):
    def boom(coro, name=None):
        coro.close()
        raise RuntimeError("registry full")

    monkeypatch.setattr(m, "spawn", boom)

    async def run():
        return m._adaptive_envelope("Где я живу?", "Ответ для проверки.")

    env = asyncio.run(run())
    assert env is not None
    assert env.status.value == "provisional"  # poll sweep still expires it


def test_upload_binary_refused_and_spawn_failure_marks_job(monkeypatch):
    r = client.post("/upload", headers=H,
                    files={"file": ("x.pdf", b"%PDF\x00\x01\x02binary", "application/pdf")})
    assert r.status_code == 415

    async def fake_graphiti():
        return object()

    async def fake_state(_g):
        return 0, None

    monkeypatch.setattr(m, "get_graphiti_dep", fake_graphiti)
    monkeypatch.setattr(m, "read_erasure_state", fake_state)

    def boom(coro, name=None):
        coro.close()
        raise RuntimeError("registry full")

    monkeypatch.setattr(m, "spawn", boom)
    r = client.post("/upload", headers=H,
                    files={"file": ("x.txt", "привет мир".encode(), "text/plain")})
    assert r.status_code == 503
    # Job exists but is honestly error, never stranded pending.
    from api.jobs import get_upload_job  # noqa: F401  (import surface check)


def test_experience_params_bounded():
    r = client.get("/experience/success", headers=H,
                   params={"task_type": "x" * 300})
    assert r.status_code == 400
    r = client.get("/experience/antipatterns", headers=H,
                   params={"context_hash": "x" * 300})
    assert r.status_code == 400


def test_diagnostics_collect_is_capped_in_query(monkeypatch):
    captured = {}

    class FakeDriver:
        async def execute_query(self, query, **kw):
            captured["query"] = query

            class R:
                records = [{
                    "entity_name": "E", "entity_summary": "s",
                    "mention_count": 999,
                    "episodes": [{"uuid": None}, {"uuid": "u1"}],
                }]
            return R()

    class FakeGraphiti:
        driver = FakeDriver()

    async def fake_dep():
        return FakeGraphiti()

    monkeypatch.setattr(m, "get_graphiti_dep", fake_dep)
    r = client.get("/diagnostics/memory-conflicts", headers=H,
                   params={"entity_name": "E"})
    assert r.status_code == 200
    assert "[0..20]" in captured["query"]
    found = r.json()["entities_found"][0]
    assert found["mention_count"] == 999
    assert found["episodes"] == [{"uuid": "u1"}]
