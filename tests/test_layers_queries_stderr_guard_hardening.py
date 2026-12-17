"""Hostile/broken sys.stderr in layers/queries/viz __main__ error guards
must not mask the exit code or leak the forged exception's secret.
Probe 2026-12-17: HOLES=72/72 -> 0/72 via safe_stderr_print (mirror of
main.py/mcp_server fix in test_hostile_stderr_entry_hardening)."""
import argparse
import ast
import builtins
import pathlib
import sys

import pytest

from core.text_utils import safe_stderr_print, safe_type_name

SECRET = "SECRET-XYZ"
ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = ["layers/l1_consolidation.py", "layers/l2_semantic.py",
         "layers/l3_fractal.py", "queries/dedupe.py",
         "queries/dedupe_entities.py", "queries/quality_check.py",
         "queries/search_strategies.py",
         "visualization/visualization_export.py"]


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


@pytest.mark.parametrize("fn", FILES)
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

    ns = dict(asyncio=A, sys=sys, argparse=argparse,
              safe_type_name=safe_type_name,
              safe_stderr_print=safe_stderr_print, __name__="__main__")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) \
                and node.id not in ns and not hasattr(builtins, node.id):
            ns[node.id] = lambda *a, **k: object()
    monkeypatch.setattr(sys, "argv",
                        ["prog", "entity"] if "l2_" in fn or "l3_" in fn
                        else ["prog"])
    monkeypatch.setattr(sys, "stderr", Hostile(werr))
    with pytest.raises(SystemExit) as ei:
        exec(code, ns)
    assert ei.value.code == want
    assert SECRET not in str(ei.value.code)


@pytest.mark.parametrize("fn", FILES)
def test_no_raw_stderr_print_in_guard_modules(fn):
    src = (ROOT / fn).read_text()
    assert "file=sys.stderr" not in src, fn
    assert "safe_stderr_print" in src, fn
