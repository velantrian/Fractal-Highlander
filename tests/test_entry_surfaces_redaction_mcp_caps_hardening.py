"""Entry surfaces (Strazh probe 2026-12-16): redaction leaks, MCP
lifecycle fail-open, experience args total, app body caps pre-parse,
static graph_data aliases, manual script gates."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- redaction
from experience.redaction import redact_text, redact_value  # noqa: E402


@pytest.mark.parametrize("text,secret", [
    ("X-Session-Id: sess_1234567890abcdef", "sess_1234567890abcdef"),
    ("Ocp-Apim-Subscription-Key: abcdef1234567890abcdef1234567890",
     "abcdef1234567890abcdef1234567890"),
    ("https://acct.blob.core.windows.net/c?sig=abcdef1234567890%3D&se=2027-01-01",
     "abcdef1234567890"),
    ("https://bucket.s3.amazonaws.com/k?X-Amz-Signature=deadbeefcafe1234567890",
     "deadbeefcafe1234567890"),
    ("groq key gsk_1234567890abcdefghijklmnopqrstuv",
     "gsk_1234567890abcdefghijklmnopqrstuv"),
    ("replicate r8_1234567890abcdefghijklmnopqrstuv",
     "r8_1234567890abcdefghijklmnopqrstuv"),
    ("perplexity pplx-1234567890abcdefghijklmnopqrstuv",
     "pplx-1234567890abcdefghijklmnopqrstuv"),
    ("AGE-SECRET-KEY-1QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQSY96KRD",
     "AGE-SECRET-KEY-1QQQ"),
    ("Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
    ('bearer "abcdefgh12345678"', "abcdefgh12345678"),
    ("bearer 'abcdefgh12345678'", "abcdefgh12345678"),
])
def test_redaction_entry_leaks(text, secret):
    out = redact_text(text)
    assert secret not in out, out
    assert "[REDACTED]" in out, out


def test_redaction_dict_keys_and_benign():
    out = redact_value({
        "pwd_hash": "$2b$12$abcdefghijklmnopqrstuv",
        "x_session_id": "sess123456",
        "subscription_key": "subkey123456",
        "token_count": 450,
        "secretary": "anna",
    })
    assert out["pwd_hash"] == "[REDACTED]"
    assert out["x_session_id"] == "[REDACTED]"
    assert out["subscription_key"] == "[REDACTED]"
    assert out["token_count"] == 450
    assert out["secretary"] == "anna"
    assert redact_text("token_count=450 secretary=anna") == \
        "token_count=450 secretary=anna"
    # Scheme label survives, value does not.
    assert redact_text("Authorization: Bearer abcdefgh12345678") == \
        "Authorization: Bearer [REDACTED]"
    assert redact_text("Proxy-Authorization: Basic dXNlcjpwYXNz") == \
        "Proxy-Authorization: Basic [REDACTED]"
    assert redact_text("basic understanding of things") == \
        "basic understanding of things"
    assert redact_text("bearer of news") == "bearer of news"


# ---------------------------------------------------------------- MCP lifecycle
from mcp_server import server as mcp  # noqa: E402


@pytest.fixture()
def mcp_state(monkeypatch):
    calls = []

    async def fake_tool(name, args):
        calls.append(name)
        return {"ok": True}

    monkeypatch.setattr(mcp, "_tool_call", fake_tool)
    monkeypatch.setattr(mcp, "_initialized", False, raising=False)
    monkeypatch.setattr(mcp, "_shutdown", False, raising=False)
    return calls


def _handle(msg):
    return asyncio.run(mcp.handle(msg))


def _call(req_id=1):
    msg = {"jsonrpc": "2.0", "method": "tools/call",
           "params": {"name": "memory.delete", "arguments": {"uuid": "x"}}}
    if req_id is not ...:
        msg["id"] = req_id
    return _handle(msg)


def test_mcp_call_before_initialize_refused(mcp_state):
    out = _call(1)
    assert out is not None and "error" in out
    assert mcp_state == []


def test_mcp_lifecycle_happy_path(mcp_state):
    out = _handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2024-11-05"}})
    assert out["result"]["serverInfo"]["name"] == "fractal-memory-mcp"
    assert _handle({"jsonrpc": "2.0",
                    "method": "notifications/initialized"}) is None
    assert _handle({"jsonrpc": "2.0", "id": 2,
                    "method": "tools/list"})["result"]["tools"]
    assert _handle({"jsonrpc": "2.0", "id": 3,
                    "method": "ping"})["result"] == {"ok": True}
    out = _call(4)
    assert "result" in out and mcp_state == ["memory.delete"]


def test_mcp_call_after_shutdown_refused(mcp_state):
    _handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert "result" in _call(2)
    assert _handle({"jsonrpc": "2.0", "id": 3,
                    "method": "shutdown"})["result"] is None
    out = _call(4)
    assert out is not None and "error" in out
    assert mcp_state == ["memory.delete"]  # only the pre-shutdown call


def test_mcp_request_without_id_not_executed(mcp_state):
    _handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert _call(...) is None          # notification-shaped tools/call
    assert _call(None) is None         # explicit id:null
    assert mcp_state == []
    # Notifications that are notifications by design still work.
    assert _handle({"method": "notifications/initialized"}) is None


# ---------------------------------------------------------------- experience total
from experience.models import ExperienceIngestRequest  # noqa: E402


def test_experience_args_count_toward_total():
    big = "a" * 90_000
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(tool_calls=[
            {"tool": "t", "args": {"blob": big}} for _ in range(200)])


def test_experience_args_nested_and_affected_files_count():
    big = "a" * 90_000
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(
            affected_files=["f" * 4000] * 1000,          # 4M
            tool_calls=[{"tool": "t",
                         "args": {"nested": [{"blob": big}]}}  # 13M in args
                        for _ in range(145)])


def test_experience_small_and_numeric_args_still_ok():
    req = ExperienceIngestRequest(tool_calls=[
        {"tool": "t", "args": {"n": i, "ok": True, "ratio": 1.5,
                               "name": "x"}}
        for i in range(1000)])
    assert len(req.tool_calls) == 1000
    # ~0.9M of args text in one call (per-string cap is 100k) is inside
    # the 16M total budget and stays legal.
    req = ExperienceIngestRequest(tool_calls=[
        {"tool": "t", "args": {f"blob{i}": "a" * 90_000 for i in range(10)}}])
    assert sum(len(v) for v in req.tool_calls[0].args.values()) == 900_000


# ---------------------------------------------------------------- app body caps + static
os.environ.setdefault("FRACTAL_API_TOKEN", "testtoken123")
import app as appmod  # noqa: E402

AUTH = {"Authorization": "Bearer testtoken123"}


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("FRACTAL_API_TOKEN", "testtoken123")
    monkeypatch.setenv("FRACTAL_MAX_UPLOAD_BYTES", "1024")
    return TestClient(appmod.app, raise_server_exceptions=False)


def test_chat_oversized_body_413_before_parse(client):
    # Wire cap is 12 bytes/char (worst legal JSON escape) over the
    # 100k char cap, so oversized means > ~1.22 MB on the wire.
    huge = {"message": "x" * 1_300_000}
    assert client.post("/chat", json=huge, headers=AUTH).status_code == 413
    assert client.post("/chat", json=huge).status_code == 413


def test_chat_at_cap_payload_not_413(client):
    # 100k Cyrillic chars = 200k UTF-8 bytes on the wire; extra field
    # forces a 422 so the handler/graph is never entered.
    payload = {"message": "я" * 100_000, "extra": 1}
    r = client.post("/chat", json=payload, headers=AUTH)
    assert r.status_code == 422, r.text[:200]
    payload = {"message": "x" * 100_001}
    assert client.post("/chat", json=payload, headers=AUTH).status_code == 422


def test_upload_oversized_413_before_spool(client):
    files = {"file": ("a.txt", b"x" * 200_000, "text/plain")}
    assert client.post("/upload", files=files, headers=AUTH).status_code == 413
    assert client.post("/upload", files=files).status_code == 413


def test_upload_at_cap_with_multipart_overhead_not_413(client):
    # File exactly at the 1024 cap + form fields; overlong source forces
    # 422 before the handler, proving the body was not early-rejected.
    files = {"file": ("a.txt", "привет".encode("cp1251") * 128, "text/plain")}
    r = client.post("/upload", files=files, headers=AUTH,
                    data={"source_description": "s" * 600})
    assert r.status_code == 422, r.text[:200]


def test_body_limit_mapping_covers_audio_and_remember():
    assert appmod._body_limit_for("/transcribe") >= 25 * 1024 * 1024
    assert appmod._body_limit_for("/transcribe") < 26 * 1024 * 1024
    assert appmod._body_limit_for("/remember") >= 12_000_000
    assert appmod._body_limit_for("/chat") < 1_300_000
    assert appmod._body_limit_for("/chat") >= 1_200_000


def test_chunked_body_over_cap_413():
    seen = []

    async def echo(scope, receive, send):
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                break
            seen.append(len(msg.get("body", b"")))
            if not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200,
                    "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    wrapped = appmod.BodyLimitMiddleware(echo)
    chunks = [b"x" * 400_000] * 4  # 1.6 MB chunked, over the /chat cap
    sent = []

    async def receive():
        if chunks:
            return {"type": "http.request", "body": chunks.pop(0),
                    "more_body": bool(chunks)}
        return {"type": "http.disconnect"}

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": "POST", "path": "/chat",
             "headers": []}
    asyncio.run(wrapped(scope, receive, send))
    assert sent[0]["status"] == 413


def test_static_graph_aliases_refused(tmp_path):
    static = tmp_path / "static"
    (static / "sub").mkdir(parents=True)
    (static / "graph_data.json").write_text('{"secret":"OWNER_GRAPH"}')
    (static / "index.html").write_text("hi")
    (static / "app.js").write_text("js")
    (tmp_path / "outside.json").write_text('{"secret":"OUTSIDE"}')
    os.symlink(static / "graph_data.json", static / "alias.json")
    os.link(static / "graph_data.json", static / "hard.json")
    os.symlink(tmp_path / "outside.json", static / "link.json")
    os.symlink(tmp_path, static / "linkdir")
    os.symlink(static / "index.html", static / "home.html")

    sa = FastAPI()
    sa.mount("/static", appmod.FractalStaticFiles(directory=str(static)),
             name="static")
    sc = TestClient(sa, raise_server_exceptions=False)
    for path in ("/static/graph_data.json", "/static/alias.json",
                 "/static/hard.json", "/static/link.json",
                 "/static/linkdir/outside.json",
                 "/static/linkdir/static/graph_data.json",
                 "/static/sub/../graph_data.json"):
        r = sc.get(path)
        assert r.status_code == 404, (path, r.status_code, r.text[:60])
        assert "OWNER_GRAPH" not in r.text and "OUTSIDE" not in r.text
    assert sc.get("/static/index.html").status_code == 200
    assert sc.get("/static/app.js").status_code == 200
    # Symlinked assets are refused outright (O_NOFOLLOW, fail closed):
    # a symlink is exactly how the graph alias used to slip through.
    assert sc.get("/static/home.html").status_code == 404


# ---------------------------------------------------------------- scripts
def _run_script(rel, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("FRACTAL_API_TOKEN", None)
    return subprocess.run([sys.executable, str(ROOT / rel), *args],
                          capture_output=True, text=True, timeout=30,
                          env=env, input="")


def test_manual_chat_api_requires_ack():
    proc = _run_script("scripts/manual_chat_api.py")
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert "real memory" in proc.stderr
    proc = _run_script("scripts/manual_chat_api.py", "--allow")
    assert proc.returncode == 2  # no abbreviation of the gate


def test_chat_stability_output_symlink_refused(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    link = tmp_path / "report.json"
    link.symlink_to(victim)
    proc = _run_script("scripts/manual/chat_stability.py",
                       "--allow-real-memory", "--output", str(link))
    assert proc.returncode != 0, (proc.stdout, proc.stderr)
    assert victim.read_text(encoding="utf-8") == "keep me"
    assert "symlink" in (proc.stderr + proc.stdout).lower()
