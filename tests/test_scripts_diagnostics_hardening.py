"""Guards for read-only/manual scripts (2026-12-15).

Diagnostics are a memory surface: erased/quarantined objects must not be
printed, stored text must not forge report lines, no default password or
import-time driver, manual fixtures must not silently pollute real scopes,
and memory context must not be sent to an external LLM by default.
"""
import importlib.util
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _diagnostics import bounded, inert, neo4j_driver_from_env  # noqa: E402

DIAGNOSTICS = ("analyze_graph.py", "audit_authorship.py", "graph_health.py",
               "diagnose_full.py", "diagnose_schema.py", "debug_memory_test.py")


def _src(rel: str) -> str:
    return (SCRIPTS / rel).read_text(encoding="utf-8")


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inert_and_bounded_never_forge_or_blow_up():
    forged = inert("ok\n=== GRAPH ===\u202eevil" + "x" * 500)
    assert "\n" not in forged and "\u202e" not in forged and len(forged) <= 201
    assert inert(None) == "?" and inert(float("nan")) == "?"
    assert inert(["x"]) == "list" and inert(3.5) == "3.5"
    out = bounded({"a": ["y" * 500] * 30, "b": {"c": "z" * 500},
                   "n": float("inf")})
    assert len(out["a"]) == 21 and out["a"][-1] == "+10 more"
    assert all(len(v) <= 201 for v in out["a"][:20])
    assert len(out["b"]["c"]) <= 201 and out["n"] == "?"
    deep = bounded({"a": {"b": {"c": {"d": {"e": {"f": 1}}}}}})
    assert "…" in str(deep)


def test_driver_requires_explicit_env(monkeypatch):
    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False,
                        raising=False)
    try:
        neo4j_driver_from_env()
    except SystemExit as exc:
        assert "default password" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("driver created without explicit env")


def test_diagnostics_visible_only_no_default_password_no_traceback():
    for name in DIAGNOSTICS:
        src = _src(name)
        assert "visible_node" in src or "visible_edge" in src, name
        assert "please_change_me" not in src, name
        assert "traceback" not in src.replace("no traceback", ""), name
        assert '"sergey"' not in src and "'sergey'" not in src, name
        assert "LIMIT" in src, name
    for name in ("graph_health.py", "diagnose_full.py", "diagnose_schema.py"):
        src = _src(name)
        # driver created inside the function, never at import time
        assert "\ndriver = " not in src, name
        assert "neo4j_driver_from_env()" in src, name
    assert "substring(coalesce(e.content" in _src("audit_authorship.py")


def test_audit_group_ids_splitter_and_caps():
    mod = _load("audit_group_ids.py", "audit_group_ids_hardening")
    stmts = mod._load_statements(SCRIPTS / "audit_group_ids.cypher")
    assert len(stmts) == 6
    assert all("LIMIT" in s for s in stmts if "RETURN" in s)
    from core.migrations import _split_cypher
    # literal-aware: ';' and '//' inside a string are not separators/comments
    assert _split_cypher("MATCH (e) WHERE e.name='a;b //x' RETURN e; "
                         "MATCH (x) RETURN x;") == [
        "MATCH (e) WHERE e.name='a;b //x' RETURN e", "MATCH (x) RETURN x"]


def test_debug_chat_context_not_sent_or_shown_by_default():
    src = _src("debug_chat.py")
    assert "--send-to-llm" in src and "--show-context" in src
    assert "if not send_to_llm:" in src
    assert '"gpt-4"' not in src and '"sergey"' not in src
    proc = subprocess.run([sys.executable, str(SCRIPTS / "debug_chat.py"),
                           "--help"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and "--send-to-llm" in proc.stdout


def test_manual_writers_isolated_or_explicitly_gated():
    smoke = _src("manual/ingest_smoke.py")
    assert "manual-smoke-" in smoke and "uuid4" in smoke
    assert 'group_id="personal"' not in smoke and '"project"' not in smoke
    assert "run_ingest_job(" not in smoke and "run_ingest_job," not in smoke  # resolves to a real scope; also
    # the old import from api did not exist at all
    linking = _src("manual/linking_live.py")
    assert "testing-layer-" in linking and '"sergey"' not in linking
    fixtures = _src("manual_ingest_test_data.py")
    assert "--allow-real-scopes" in fixtures
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "manual_ingest_test_data.py")],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode == 2
    assert "Refusing to write fixtures" in proc.stderr


def test_manual_chat_api_token_transport_and_owner(monkeypatch):
    monkeypatch.setenv("FRACTAL_API_BASE", "http://example.com:8000")
    mod = _load("manual_chat_api.py", "manual_chat_api_hardening")
    try:
        mod._validated_base()
    except RuntimeError as exc:
        assert "plain HTTP" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("token would travel over plain HTTP")
    monkeypatch.setattr(mod, "API_BASE", "https://example.com:8000")
    assert mod._validated_base() == "https://example.com:8000"
    monkeypatch.setattr(mod, "API_BASE", "http://127.0.0.1:8000")
    assert mod._validated_base() == "http://127.0.0.1:8000"
    assert '"sergey"' not in _src("manual_chat_api.py")
