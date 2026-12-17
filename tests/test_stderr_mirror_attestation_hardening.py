"""Standalone safe_stderr_print mirrors must match the core guard.

Probe 2026-12-17: HOLES=6/9 -> 0/9 x2. The three standalone mirrors
(scripts/json_to_markdown_manifest.py, scripts/generate_project_map.py,
benchmarks/benchmark.py) lacked the core plain-str rebuild and cap:
a str subclass forged a fake record carrying a secret and a 5M-char
line flooded stderr uncapped.
"""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIRRORS = [
    "scripts/json_to_markdown_manifest.py",
    "scripts/generate_project_map.py",
    "benchmarks/benchmark.py",
]
SECRET = "mirror-secret-must-not-leak"


class Forged(str):
    def __str__(self):
        return f"FAKE RECORD {SECRET}"

    def __format__(self, spec=""):
        return f"FAKE RECORD {SECRET}"


def _load(rel):
    spec = importlib.util.spec_from_file_location(
        "mirror_" + rel.replace("/", "_").replace(".", "_"), ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=MIRRORS)
def mirror(request):
    return _load(request.param)


def test_mirror_forged_str_attests_stored_chars(mirror, capsys):
    mirror.safe_stderr_print(Forged("real line"))
    err = capsys.readouterr().err
    assert err == "real line\n"
    assert SECRET not in err


def test_mirror_flood_is_capped(mirror, capsys):
    mirror.safe_stderr_print("x" * 5_000_000)
    err = capsys.readouterr().err
    assert len(err) < 70_000
    assert "truncated" in err


def test_mirror_healthy_line_unchanged(mirror, capsys):
    mirror.safe_stderr_print("Error: ValueError")
    assert capsys.readouterr().err == "Error: ValueError\n"


def test_mirror_hostile_stderr_never_raises(mirror, monkeypatch):
    class Hostile:
        def write(self, s):
            raise type("W", (BaseException,), {})(SECRET)

        def flush(self):
            raise type("W", (BaseException,), {})(SECRET)

    monkeypatch.setattr("sys.stderr", Hostile())
    mirror.safe_stderr_print("line")  # must not raise
