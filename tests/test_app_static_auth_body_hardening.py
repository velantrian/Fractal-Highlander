"""app.py static/auth/body hardening (probed 2026-12-16, Strazh):

1. static/ copies/backups/dotfiles served without a token; a hardlink
   alias orphaned by re-export (atomic replace) or canonical deletion
   became public. Only public asset types may be served, never JSON,
   dotfiles or *.bak, and the graph must not be reachable under any
   name/alias (symlink, hardlink, JSON-shaped copy).
2. TOCTOU: path checked, then re-opened for the body; swapping in a
   symlink to the graph after the check served the graph. GET / and
   the visualization page had no identity check at all. Open once
   with O_NOFOLLOW, fstat the fd, serve from that fd.
3. The body was parsed before the token check: no-auth POSTs pulled
   the whole body before 401. Early pure-ASGI auth for protected
   routes, before routing/parsing; public routes stay public.
4. Wire cap (2 bytes/char) rejected legal at-cap payloads of emoji /
   CJK / \\u-escaped JSON. Wire budget must cover the worst legal
   JSON encoding; the char cap stays the boundary.
5. Chunked / lying-length oversized bodies surfaced as 400 "error
   parsing the body" instead of 413.
6. Null byte in a static path raised ValueError -> 500.
7. GET bodies were drained without any cap.
"""
import asyncio
import json
import os

os.environ.setdefault("FRACTAL_API_TOKEN", "test-token-123")
os.environ.setdefault("FRACTAL_USER_ID", "velan")

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app as appmod

TOKEN = "test-token-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
GRAPH = '{"secret":"OWNER_GRAPH"}'


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setenv("FRACTAL_API_TOKEN", TOKEN)


@pytest.fixture()
def client():
    return TestClient(appmod.app, raise_server_exceptions=False)


async def _raw(app, method, path, chunks, headers=None):
    """Raw ASGI call; returns (status, bytes_pulled_from_client, body)."""
    sent, pulled = [], [0]
    queue = list(chunks)

    async def receive():
        if queue:
            chunk = queue.pop(0)
            pulled[0] += len(chunk)
            return {"type": "http.request", "body": chunk,
                    "more_body": bool(queue)}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "http_version": "1.1", "method": method,
             "path": path, "raw_path": path.encode("utf-8", "surrogateescape"),
             "query_string": b"", "root_path": "", "headers": headers or [],
             "client": ("127.0.0.1", 1), "server": ("t", 80), "scheme": "http"}
    await asyncio.wait_for(app(scope, receive, send), timeout=15)
    status = next((m["status"] for m in sent
                   if m["type"] == "http.response.start"), None)
    body = b"".join(m.get("body", b"") for m in sent
                    if m["type"] == "http.response.body")
    return status, pulled[0], body


def _static_client(tmp_path):
    static = tmp_path / "static"
    (static / "sub").mkdir(parents=True)
    (static / "graph_data.json").write_text(GRAPH)
    (static / "index.html").write_text("<html>hi</html>")
    (static / "app.js").write_text("console.log(1)")
    (static / "style.css").write_text("body{}")
    (static / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    (static / "sub" / "app.js").write_text("console.log(2)")
    sa = FastAPI()
    sa.mount("/static", appmod.FractalStaticFiles(directory=str(static)),
             name="static")
    return static, TestClient(sa, raise_server_exceptions=False)


# ------------------------------------------------------------------ 1+6
def test_static_only_public_assets_served(tmp_path):
    static, sc = _static_client(tmp_path)
    (static / "backup.json").write_text(GRAPH)          # plain copy
    (static / ".env").write_text("SECRET_DOTENV")
    (static / "app.js.bak").write_text("BAK")
    (static / "notes.txt").write_text("txt")
    (static / "innocent.json").write_text('{"ok":true}')
    (static / "evil.html").write_text(GRAPH)            # copy, asset name
    (static / "evil.js").write_text(GRAPH)
    (static / "evil.png").write_text(GRAPH)
    (static / ".hidden.js").write_text("x")
    (static / ".hidden").mkdir()
    (static / ".hidden" / "app.js").write_text("x")
    os.symlink(static / "graph_data.json", static / "alias.js")
    os.symlink(static / "index.html", static / "home.html")
    for path in ("/static/graph_data.json", "/static/backup.json",
                 "/static/.env", "/static/app.js.bak", "/static/notes.txt",
                 "/static/innocent.json", "/static/evil.html",
                 "/static/evil.js", "/static/evil.png",
                 "/static/.hidden.js", "/static/.hidden/app.js",
                 "/static/alias.js", "/static/home.html",
                 "/static/sub/../graph_data.json", "/static/sub/",
                 "/static/sub"):
        r = sc.get(path)
        assert r.status_code == 404, (path, r.status_code, r.text[:60])
        assert "OWNER_GRAPH" not in r.text and "SECRET_DOTENV" not in r.text
    for path in ("/static/index.html", "/static/app.js", "/static/style.css",
                 "/static/logo.png", "/static/sub/app.js"):
        assert sc.get(path).status_code == 200, path
    assert sc.head("/static/app.js").status_code == 200
    assert sc.post("/static/app.js").status_code == 405


def test_static_hardlink_alias_orphaned_by_reexport_stays_hidden(tmp_path):
    static, sc = _static_client(tmp_path)
    os.link(static / "graph_data.json", static / "hard.js")
    assert sc.get("/static/hard.js").status_code == 404
    # Re-export: atomic replace gives the canonical name a new inode;
    # the hardlink keeps the old graph and must not become public.
    tmp = static / ".graph_data.tmp"
    tmp.write_text('{"secret":"OWNER_GRAPH_V2"}')
    os.replace(tmp, static / "graph_data.json")
    r = sc.get("/static/hard.js")
    assert r.status_code == 404 and "OWNER_GRAPH" not in r.text
    # Canonical deleted: the orphan is still not a public asset.
    os.unlink(static / "graph_data.json")
    r = sc.get("/static/hard.js")
    assert r.status_code == 404 and "OWNER_GRAPH" not in r.text


def test_static_null_byte_is_404_not_500(tmp_path):
    static, sc = _static_client(tmp_path)
    sa = sc.app
    for path in ("/static/graph_data.json\x00.png", "/static/\x00",
                 "/static/index.html\x00"):
        status, _, body = asyncio.run(_raw(sa, "GET", path, [b""]))
        assert status == 404, (path, status)
        assert b"OWNER_GRAPH" not in body


# -------------------------------------------------------------------- 2
def test_static_body_comes_from_checked_fd_not_reopened_path(tmp_path):
    static, _ = _static_client(tmp_path)
    (static / "innocent.js").write_text("console.log('innocent')")

    async def run():
        fs = appmod.FractalStaticFiles(directory=str(static))
        scope = {"type": "http", "method": "GET", "headers": []}
        resp = await fs.get_response("innocent.js", scope)
        assert resp.status_code == 200
        # Swap after the check, before the body is read.
        os.unlink(static / "innocent.js")
        os.symlink(static / "graph_data.json", static / "innocent.js")
        out = []

        async def send(m):
            if m["type"] == "http.response.body":
                out.append(m.get("body", b""))

        async def receive():
            await asyncio.sleep(3600)  # no disconnect while body streams
            return {"type": "http.disconnect"}

        await resp(scope, receive, send)
        return b"".join(out)

    body = asyncio.run(run())
    assert b"innocent" in body and b"OWNER_GRAPH" not in body


def test_root_and_visualization_refuse_symlink_to_graph(tmp_path, monkeypatch, client):
    static, _ = _static_client(tmp_path)
    for name in ("index.html", "visualization.html"):
        target = static / name
        if target.exists():
            target.unlink()
        os.symlink(static / "graph_data.json", target)
    monkeypatch.setattr(appmod, "static_dir", static)
    for path in ("/", "/visualization/visualization.html"):
        r = client.get(path)
        assert r.status_code == 404, (path, r.status_code)
        assert "OWNER_GRAPH" not in r.text
    # Real files still serve.
    for name, text in (("index.html", "<html>root</html>"),
                       ("visualization.html", "<html>viz</html>")):
        (static / name).unlink()
        (static / name).write_text(text)
    assert client.get("/").status_code == 200
    assert client.get("/visualization/visualization.html").status_code == 200


# -------------------------------------------------------------------- 3
def test_noauth_body_is_not_pulled_before_401():
    cases = [
        ("/chat", json.dumps({"message": "x" * 200_000}).encode(),
         [(b"content-type", b"application/json")]),
        ("/upload",
         b"--B\r\nContent-Disposition: form-data; name=\"file\"; "
         b"filename=\"a.txt\"\r\n\r\n" + b"x" * 500_000 + b"\r\n--B--\r\n",
         [(b"content-type", b"multipart/form-data; boundary=B")]),
        ("/experience/ingest",
         json.dumps({"goal": "x" * 5_000_000}).encode(),
         [(b"content-type", b"application/json")]),
        ("/remember", json.dumps({"text": "x" * 500_000}).encode(),
         [(b"content-type", b"application/json")]),
    ]
    for path, body, headers in cases:
        status, pulled, _ = asyncio.run(_raw(
            appmod.app, "POST", path, [body],
            headers + [(b"content-length", str(len(body)).encode())]))
        assert status == 401, (path, status)
        assert pulled == 0, (path, pulled)
    # Wrong token likewise; unconfigured token is 503, still no pull.
    body = json.dumps({"message": "x" * 200_000}).encode()
    status, pulled, _ = asyncio.run(_raw(
        appmod.app, "POST", "/chat", [body],
        [(b"content-type", b"application/json"),
         (b"authorization", b"Bearer wrong"),
         (b"content-length", str(len(body)).encode())]))
    assert (status, pulled) == (401, 0)


def test_noauth_unconfigured_token_503_without_pull(monkeypatch):
    monkeypatch.delenv("FRACTAL_API_TOKEN", raising=False)
    body = json.dumps({"message": "x" * 200_000}).encode()
    status, pulled, _ = asyncio.run(_raw(
        appmod.app, "POST", "/chat", [body],
        [(b"content-type", b"application/json"),
         (b"content-length", str(len(body)).encode())]))
    assert (status, pulled) == (503, 0)


def test_public_routes_stay_public_and_unknown_stays_404(client):
    assert client.get("/").status_code == 200
    assert client.get("/visualization/visualization.html").status_code == 200
    assert client.get("/static/index.js").status_code == 200
    assert client.get("/health").status_code in (200, 503)  # never auth
    assert client.post("/unknown", json={}).status_code == 404
    assert client.get("/docs").status_code == 404
    for path in ("/persist/abc", "/answer/abc", "/answer-stats",
                 "/upload/status/abc", "/knowledge/search?q=x",
                 "/experience/success", "/diagnostics/memory-conflicts?entity_name=x",
                 "/visualization/graph_data.json"):
        assert client.get(path).status_code == 401, path


# -------------------------------------------------------------------- 4
def test_at_char_cap_payloads_pass_wire_cap(client):
    # extra field forces 422 after parsing: proves the wire cap let a
    # legal at-char-cap payload through (422, not 413) without ever
    # entering the handler/graph.
    for msg in ("\U0001F600" * 100_000, "漢" * 100_000, "я" * 100_000):
        payload = json.dumps({"message": msg, "extra": 1},
                             ensure_ascii=False).encode()
        r = client.post("/chat", content=payload,
                        headers={**AUTH, "Content-Type": "application/json"})
        assert r.status_code == 422, (len(payload), r.status_code)
    escaped = b'{"message":"' + b"\\u044f" * 100_000 + b'","extra":1}'
    r = client.post("/chat", content=escaped,
                    headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 422, r.status_code
    # Astral chars escaped as surrogate pairs: 12 wire bytes per char.
    escaped = b'{"message":"' + b"\\ud83d\\ude00" * 100_000 + b'","extra":1}'
    r = client.post("/chat", content=escaped,
                    headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 422, r.status_code
    payload = json.dumps({"text": "\U0001F600" * 1_000_000, "extra": 1},
                         ensure_ascii=False).encode()
    r = client.post("/remember", content=payload,
                    headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 422, r.status_code
    # Char cap remains the boundary: 100_001 chars is refused (422).
    r = client.post("/chat", json={"message": "x" * 100_001}, headers=AUTH)
    assert r.status_code == 422


# -------------------------------------------------------------------- 5
def test_chunked_and_lying_length_oversized_is_413_not_400():
    auth = [(b"content-type", b"application/json"),
            (b"authorization", f"Bearer {TOKEN}".encode())]
    # /delete cap is 16 KiB: chunked, no Content-Length.
    chunks = [b'{"uuid":"' + b"x" * 10_000, b"x" * 10_000 + b'"}']
    status, _, _ = asyncio.run(_raw(appmod.app, "POST", "/delete", chunks, auth))
    assert status == 413, status
    # Lying Content-Length.
    status, _, _ = asyncio.run(_raw(
        appmod.app, "POST", "/delete", chunks,
        auth + [(b"content-length", b"10")]))
    assert status == 413, status
    # Honest oversized Content-Length still 413, body never pulled.
    body = b"x" * 100_000
    status, pulled, _ = asyncio.run(_raw(
        appmod.app, "POST", "/delete", [body],
        auth + [(b"content-length", str(len(body)).encode())]))
    assert (status, pulled) == (413, 0)


# -------------------------------------------------------------------- 7
def test_get_body_capped_or_ignored():
    body = b"x" * 2_000_000
    # Honest Content-Length over the GET cap: 413, nothing pulled.
    status, pulled, _ = asyncio.run(_raw(
        appmod.app, "GET", "/static/index.html", [body],
        [(b"content-length", str(len(body)).encode())]))
    assert (status, pulled) == (413, 0), (status, pulled)
    # Chunked GET body: ignored, never drained, asset still served.
    chunks = [b"x" * 500_000] * 4
    status, pulled, resp_body = asyncio.run(_raw(
        appmod.app, "GET", "/static/index.html", chunks, []))
    assert status == 200 and pulled == 0 and resp_body
    status, pulled, _ = asyncio.run(_raw(
        appmod.app, "HEAD", "/static/index.html", [body],
        [(b"content-length", str(len(body)).encode())]))
    assert (status, pulled) == (413, 0), (status, pulled)
