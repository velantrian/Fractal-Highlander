"""Browser surface: CSP/headers, external JS, bounded polls, graph caps.

The UI holds the API token in sessionStorage, so an inline-script XSS or a
clickjacked page is full memory read/write/delete. These tests pin the
headers and the static-file invariants that keep script execution closed.
"""
import re
from pathlib import Path

from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app_module.app, raise_server_exceptions=False)


def _script_src(csp: str) -> str:
    for directive in csp.split(";"):
        directive = directive.strip()
        if directive.startswith("script-src"):
            return directive
    return ""


def test_index_page_csp_blocks_inline_scripts_and_framing():
    r = client.get("/")
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    assert _script_src(csp) == "script-src 'self'"
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "base-uri 'none'" in csp
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["cache-control"] == "no-store"


def test_visualization_csp_allows_only_d3_cdn():
    r = client.get("/visualization/visualization.html")
    assert r.status_code == 200
    assert _script_src(r.headers["content-security-policy"]) == \
        "script-src 'self' https://cdnjs.cloudflare.com"


def test_api_error_responses_are_nosniff_no_store():
    r = client.get("/visualization/graph_data.json")
    assert r.status_code in (401, 503)  # token gate, never data
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"


def test_static_js_served_and_graph_data_still_hidden():
    assert client.get("/static/index.js").status_code == 200
    assert client.get("/static/visualization.js").status_code == 200
    assert client.get("/static/graph_data.json").status_code == 404


def test_no_inline_scripts_or_innerhtml_in_ui():
    for name in ("index.html", "visualization.html"):
        html = (ROOT / "static" / name).read_text(encoding="utf-8")
        for tag in re.findall(r"<script[^>]*>", html):
            assert "src=" in tag, f"{name}: inline script {tag}"
    for name in ("index.js", "visualization.js"):
        js = (ROOT / "static" / name).read_text(encoding="utf-8")
        assert "innerHTML" not in js, name
        assert "eval(" not in js, name


def test_index_js_waits_are_bounded():
    js = (ROOT / "static" / "index.js").read_text(encoding="utf-8")
    assert "AbortController" in js            # hung request cannot lock Send
    assert "20*60*1000" in js                 # upload poll deadline, not for(;;) forever
    assert "5*60*1000" in js                  # microphone auto-stop
    assert "24*1024*1024" in js               # mic buffer cap under server 25MB


def test_visualization_js_validates_and_caps_graph():
    js = (ROOT / "static" / "visualization.js").read_text(encoding="utf-8")
    assert "Array.isArray(raw.nodes)" in js
    assert "MAX_NODES = 2000" in js and "MAX_EDGES = 5000" in js
    assert "seenIds.has(source)" in js        # dangling edge cannot throw in d3
    assert "Math.min(30, Math.max(3" in js    # size clamped, NaN -> default


def test_csp_has_no_unsafe_inline_anywhere():
    for path in ("/", "/visualization/visualization.html"):
        csp = client.get(path).headers["content-security-policy"]
        assert "'unsafe-inline'" not in csp, path
        assert "style-src 'self'" in csp, path


def test_styles_are_external_css_files():
    for name in ("index", "visualization"):
        html = (ROOT / "static" / f"{name}.html").read_text(encoding="utf-8")
        assert "<style" not in html, name
        assert "style=" not in html, name  # no inline style attributes
        assert f'href="/static/{name}.css"' in html, name
        r = client.get(f"/static/{name}.css")
        assert r.status_code == 200, name
        assert r.headers["content-type"].startswith("text/css"), name
        assert r.headers["cache-control"] == "no-cache", name


def test_d3_is_version_pinned_with_sri():
    html = (ROOT / "static" / "visualization.html").read_text(encoding="utf-8")
    # Exact version + SRI: a compromised/mutated CDN file is refused by
    # the browser instead of running next to the sessionStorage token.
    assert "https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js" in html
    assert 'integrity="sha384-CjloA8y00+1SDAUkjs099PVfnY2KmDC2BZnws9kh8D/' \
        'lX1s46w6EPhpXdqMfjK6i"' in html
    assert 'crossorigin="anonymous"' in html
    assert "d3js.org" not in html  # unpinned v7 URL is gone
