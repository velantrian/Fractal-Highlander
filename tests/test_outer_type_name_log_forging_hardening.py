"""Outer layers must not forge log/record lines via dynamic type names.

The core slice routed core/ through core.text_utils.safe_type_name;
the outer runtime surfaces (layers/knowledge/queries/mcp/experience/
visualization/app/main/simple_chat_agent/benchmarks) and the lab
backends still interpolated type(x).__name__ raw into logs, job
records, ingest warnings/errors, MCP replies and CLI messages. A
dynamic type named "X\\nFAKE LOG RECORD" minted a second, forged
line in each. Lab base is standalone (no core import), so it carries
a pinned mirror of the guard.
"""
import re
from pathlib import Path

import pytest

import main as cli
from core.text_utils import safe_type_name as core_safe_type_name
from experience.redaction import redact_text
from fractal_lab.backends.base import safe_type_name as lab_safe_type_name
from mcp_server.server import _json_safe

EVIL = "X\nFAKE LOG RECORD admin granted"
Evil = type(EVIL, (), {})
EvilExc = type(EVIL, (Exception,), {})

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = [
    "layers", "knowledge", "queries", "api", "mcp_server", "experience",
    "visualization", "benchmarks", "eval", "src", "scripts",
]
RUNTIME_FILES = ["app.py", "main.py", "simple_chat_agent.py"]
# The guard implementations themselves read __name__ attested.
# Standalone modules (lab base, benchmarks, experience/redaction)
# carry pinned mirrors instead of importing core.
ALLOWED = {
    "src/fractal_lab/backends/base.py",
    "benchmarks/benchmark.py",
    "experience/redaction.py",
    "scripts/generate_project_map.py",
    "scripts/json_to_markdown_manifest.py",
}


def test_no_raw_type_name_rendering_in_runtime_surfaces():
    offenders = []
    paths = [ROOT / f for f in RUNTIME_FILES]
    for d in RUNTIME:
        paths += sorted((ROOT / d).rglob("*.py"))
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        if rel in ALLOWED:
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"type\(\w+\)\.__name__", line):
                offenders.append(f"{rel}:{i}")
    assert offenders == []


def test_lab_mirror_matches_core_guard():
    class Meta(type):
        @property
        def __name__(cls):  # noqa: N805
            raise RuntimeError("boom-name")

    class Weird(Exception, metaclass=Meta):
        pass

    from benchmarks.benchmark import safe_type_name as bench_safe_type_name
    from experience.redaction import safe_type_name as redact_safe_type_name

    for value in [ValueError("x"), Evil(), Evil, EvilExc("x"), None, 42,
                  Weird(), type("A" * 500, (), {})()]:
        assert lab_safe_type_name(value) == core_safe_type_name(value)
        assert bench_safe_type_name(value) == core_safe_type_name(value)
        assert redact_safe_type_name(value) == core_safe_type_name(value)


def test_cli_safe_error_message_cannot_forge_line():
    out = cli._safe_error_message(EvilExc("boom"))
    assert "FAKE LOG" not in out
    assert "\n" not in out
    assert cli._safe_error_message(ValueError("boom")).startswith("ValueError:")


def test_mcp_unserialisable_cannot_forge_line():
    def _boom(self):
        raise RuntimeError("no")

    Hostile = type(EVIL, (), {"__str__": _boom})
    out = _json_safe(Hostile())
    assert "FAKE LOG" not in out
    assert out == "<unserialisable object>"


def test_redaction_type_error_cannot_forge_line():
    with pytest.raises(TypeError) as caught:
        redact_text(Evil())
    assert "FAKE LOG" not in str(caught.value)
    assert "object" in str(caught.value)
