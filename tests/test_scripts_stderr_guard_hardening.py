"""Hostile/broken sys.stderr in scripts/ __main__ error guards must
not mask the exit code or leak the forged exception's secret.
Probe 2026-12-17: HOLES=216/216 over 24 scripts -> 0 via
safe_stderr_print (88 raw sites in 25 files incl. _api_client;
mirror of layers/queries fix in
test_layers_queries_stderr_guard_hardening)."""
import argparse
import ast
import builtins
import pathlib
import sys

import pytest

from core.text_utils import safe_stderr_print, safe_type_name

SECRET = "s3cr3t-scripts-stderr"
ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = ["benchmarks/benchmark.py", "scripts/_api_client.py", "scripts/analyze_graph.py",
         "scripts/audit_authorship.py", "scripts/audit_group_ids.py",
         "scripts/backfill_episode_embeddings.py",
         "scripts/backup_manifest.py", "scripts/debug_chat.py",
         "scripts/debug_memory_test.py", "scripts/diagnose.py",
         "scripts/diagnose_full.py", "scripts/diagnose_schema.py",
         "scripts/erasure_dry_run.py", "scripts/generate_project_map.py",
         "scripts/graph_analytics_preview.py", "scripts/graph_health.py",
         "scripts/json_to_markdown_manifest.py",
         "scripts/manual/chat_memory_v2.py",
         "scripts/manual/chat_stability.py",
         "scripts/manual/ingest_smoke.py", "scripts/manual/linking_live.py",
         "scripts/manual_chat_api.py", "scripts/manual_ingest_test_data.py",
         "scripts/provenance_migration.py", "scripts/test_neo4j.py",
         "scripts/test_upload_chat_stability.py"]
# Standalone scripts (no core import) carry a local mirror; its one
# raw print is the guarded body itself.
STANDALONE = {"benchmarks/benchmark.py",
              "scripts/generate_project_map.py",
              "scripts/json_to_markdown_manifest.py"}
GUARD_FILES = [f for f in FILES if f != "scripts/_api_client.py"]


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def write(self, s):
        raise self.exc

    def flush(self):
        raise self.exc

    def writelines(self, lines):
        raise self.exc


WRITERS = [BrokenPipeError(SECRET),
           type("W", (BaseException,), {})(SECRET),
           SystemExit(SECRET)]


def _guard_code(fn):
    tree = ast.parse((ROOT / fn).read_text())
    for node in tree.body:
        if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
            return compile(ast.Module(body=node.body, type_ignores=[]),
                           fn, "exec"), tree
    raise AssertionError(f"no __main__ guard in {fn}")


@pytest.mark.parametrize("fn", GUARD_FILES)
@pytest.mark.parametrize("werr", WRITERS)
@pytest.mark.parametrize("func_exc,want", [
    (KeyboardInterrupt(SECRET), 130), (RuntimeError(SECRET), 1),
    (SystemExit(SECRET), 1)])
def test_guard_exit_code_survives_hostile_stderr(monkeypatch, fn, werr,
                                                  func_exc, want):
    code, tree = _guard_code(fn)

    class A:
        @staticmethod
        def run(coro=None, *a, **k):
            raise func_exc

    def raiser(*a, **k):
        raise func_exc

    ns = dict(asyncio=A, sys=sys, argparse=argparse, __doc__="",
              safe_type_name=safe_type_name,
              safe_stderr_print=safe_stderr_print, __name__="__main__")
    monkeypatch.setattr(sys, "argv", ["prog", "--allow-real-scopes"]
                        if "manual_ingest" in fn else ["prog"])
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) \
                and node.id not in ns and not hasattr(builtins, node.id):
            ns[node.id] = raiser
    monkeypatch.setattr(sys, "stderr", Hostile(werr))
    with pytest.raises(SystemExit) as ei:
        exec(code, ns)
    assert ei.value.code == want
    assert SECRET not in str(ei.value.code)


@pytest.mark.parametrize("fn", FILES)
def test_no_raw_stderr_print_in_scripts(fn):
    src = (ROOT / fn).read_text()
    assert "safe_stderr_print" in src, fn
    raw = src.count("file=sys.stderr")
    assert raw == (1 if fn in STANDALONE else 0), (fn, raw)


def test_no_raw_stderr_print_anywhere_in_scripts():
    # Global guard: a new script must not reintroduce the raw form
    # (standalone mirrors above are the only sanctioned bodies).
    offenders = []
    for p in sorted(list((ROOT / "scripts").rglob("*.py"))
                    + list((ROOT / "benchmarks").rglob("*.py"))):
        rel = str(p.relative_to(ROOT))
        raw = p.read_text().count("file=sys.stderr")
        if raw != (1 if rel in STANDALONE else 0):
            offenders.append((rel, raw))
    assert offenders == []
