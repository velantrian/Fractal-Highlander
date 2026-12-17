"""Hostile/broken sys.stderr in entry error paths must not mask the
real error, replace the exit code, or lose the MCP error reply.
Probe 2026-12-17: main() HOLES=9/9 -> 0/9 via safe_stderr_print."""
import pathlib, sys
import pytest
import main as cli
from core.text_utils import safe_stderr_print

SECRET = "SECRET-STDERR-123"
ROOT = pathlib.Path(__file__).resolve().parents[1]

class Hostile:
    def __init__(self, exc): self.exc = exc
    def write(self, s): raise self.exc
    def flush(self): raise self.exc
    def writelines(self, lines): raise self.exc

WRITERS = [BrokenPipeError(SECRET), OSError(SECRET),
           type("W", (BaseException,), {})(SECRET),
           KeyboardInterrupt(SECRET), SystemExit(SECRET)]

@pytest.mark.parametrize("werr", WRITERS)
def test_safe_stderr_print_never_raises(monkeypatch, werr):
    monkeypatch.setattr(sys, "stderr", Hostile(werr))
    safe_stderr_print("line")  # no raise, secret never propagates

def test_safe_stderr_print_healthy(capsys):
    safe_stderr_print("hello-stderr")
    assert "hello-stderr" in capsys.readouterr().err

@pytest.mark.parametrize("werr", WRITERS)
@pytest.mark.parametrize("func_exc,want", [
    (KeyboardInterrupt(SECRET), 130), (RuntimeError(SECRET), 1),
    (type("Forged", (BaseException,), {})(SECRET), 1),
    (SystemExit(SECRET), 1)])
def test_main_exit_code_survives_hostile_stderr(monkeypatch, werr, func_exc, want):
    async def boom(args): raise func_exc
    class P:
        def parse_args(self):
            class A: func = staticmethod(boom)
            return A()
    monkeypatch.setattr(cli, "build_parser", lambda: P())
    monkeypatch.setattr(sys, "stderr", Hostile(werr))
    with pytest.raises(SystemExit) as ei:
        cli.main()
    assert ei.value.code == want
    assert SECRET not in str(ei.value)

def test_no_raw_stderr_print_in_entries():
    for fn in ("main.py", "mcp_server/server.py"):
        src = (ROOT / fn).read_text()
        assert "file=sys.stderr" not in src, fn
        assert "safe_stderr_print" in src, fn
