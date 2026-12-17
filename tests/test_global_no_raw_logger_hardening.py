"""Global hostile-logger regression guard for the whole runtime.

The 2026-12-17 hostile-logger wave converted every raw
``logger.<level>(...)`` call in the runtime to a central per-module
``_safe_log`` (a hostile/broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException(secret) must never
mask the outcome it merely reports or leak its message). Per-module
tests guard the modules they touched; this guard covers the whole
runtime tree so a new module -- or a new raw site in an old one --
cannot silently reopen the class.

Scope: runtime packages and entry points. Excluded on purpose:
``experiments/`` (frozen checkpoint snapshots, not runtime),
``tests/`` (test doubles may log raw), ``.venv/`` (third party).
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIRS = (
    "api", "core", "knowledge", "layers", "queries", "visualization",
    "scripts", "src", "mcp_server", "experience", "benchmarks", "eval",
)
RUNTIME_FILES = ("main.py", "app.py", "simple_chat_agent.py")
LEVELS = {"debug", "info", "warning", "error", "exception",
          "critical", "log"}
RECEIVERS = {"logger", "log", "_logger", "LOGGER", "_log", "logging"}


def _is_raw_log_call(node):
    """True for logger.info(...), self.logger.warning(...),
    logging.error(...), getLogger(__name__).info(...) -- but not for
    the guarded getattr(logger, level)(...) inside _safe_log."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr not in LEVELS:
        return False
    recv = func.value
    if isinstance(recv, ast.Name):
        return recv.id in RECEIVERS
    if isinstance(recv, ast.Attribute):
        return recv.attr in RECEIVERS
    if isinstance(recv, ast.Call):
        inner = recv.func
        name = inner.id if isinstance(inner, ast.Name) else (
            inner.attr if isinstance(inner, ast.Attribute) else None)
        return name == "getLogger"
    return False


def _raw_sites(source):
    tree = ast.parse(source)
    return [node.lineno for node in ast.walk(tree)
            if _is_raw_log_call(node)]


def _runtime_files():
    files = []
    for dirname in RUNTIME_DIRS:
        files.extend(sorted((ROOT / dirname).rglob("*.py")))
    files.extend(ROOT / name for name in RUNTIME_FILES)
    return [f for f in files if f.is_file()]


def test_no_raw_logger_calls_in_runtime():
    offenders = []
    for path in _runtime_files():
        for lineno in _raw_sites(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert offenders == [], (
        "raw logger calls reopen the hostile-logger class; "
        f"route them through the module _safe_log: {offenders}")


def test_guard_actually_covers_the_runtime():
    files = _runtime_files()
    # 129 files at introduction (2026-12-17); a collapsed scope
    # (renamed dir, broken glob) must fail loudly, not pass empty.
    assert len(files) >= 100
    names = {f.name for f in files}
    assert {"authorship.py", "embeddings.py", "app.py",
            "simple_chat_agent.py"} <= names


def test_guard_detects_synthetic_raw_sites():
    assert _raw_sites("logger.info('x')\n") == [1]
    assert _raw_sites("self.logger.warning('x')\n") == [1]
    assert _raw_sites("logging.error('x')\n") == [1]
    assert _raw_sites("getLogger(__name__).debug('x')\n") == [1]
    assert _raw_sites("log.exception('x')\n") == [1]
    # The guarded form and honest non-logger calls stay clean.
    assert _raw_sites("_safe_log('info', 'x')\n") == []
    assert _raw_sites("getattr(logger, level)('x')\n") == []
    assert _raw_sites("driver.execute_query('x')\n") == []
