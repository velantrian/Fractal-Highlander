"""safe_stderr_print: a non-str whose __str__ returns a str subclass.

Probe 2026-12-17 (hidden_files/stderr-nonstd-probe-2026-12-17-0646.py):
HOLES=8/36 x2. The plain-str rebuild only ran for direct str input;
for non-str input str(text) could return a str subclass overriding
__str__/__format__, and print() then attested the forged record
(carrying a secret) instead of the stored characters -- in
core.text_utils.safe_stderr_print and all three standalone mirrors
(scripts/json_to_markdown_manifest.py, scripts/generate_project_map.py,
benchmarks/benchmark.py). A lying __len__ on that subclass also
defeated the flood cap check.
"""
import importlib.util
import pathlib

import pytest

from core.text_utils import safe_stderr_print as core_print

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIRRORS = [
    "scripts/json_to_markdown_manifest.py",
    "scripts/generate_project_map.py",
    "benchmarks/benchmark.py",
]
SECRET = "SECRET_FORGED_RECORD"


class Forged(str):
    def __str__(self):
        return f"FAKE RECORD {SECRET}"

    def __format__(self, spec=""):
        return f"FAKE RECORD {SECRET}"


class LyingLen(Forged):
    def __len__(self):
        return 1


def _load(rel):
    spec = importlib.util.spec_from_file_location(
        "mirror_" + rel.replace("/", "_").replace(".", "_"), ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.safe_stderr_print


@pytest.fixture(params=["core"] + MIRRORS)
def stderr_print(request):
    if request.param == "core":
        return core_print
    return _load(request.param)


class ReturnsForged:
    def __str__(self):
        return Forged("honest-stored")


class ReturnsLyingFlood:
    def __str__(self):
        return LyingLen("x" * 200_000)


class ReturnsHuge:
    def __str__(self):
        return "y" * 200_000


class RaisesBase:
    def __str__(self):
        raise KeyboardInterrupt(SECRET)


def test_nonstd_forged_str_attests_stored_chars(stderr_print, capsys):
    stderr_print(ReturnsForged())
    err = capsys.readouterr().err
    assert err == "honest-stored\n"
    assert SECRET not in err


def test_nonstd_lying_len_flood_is_capped(stderr_print, capsys):
    stderr_print(ReturnsLyingFlood())
    err = capsys.readouterr().err
    assert len(err) < 70_000
    assert "truncated" in err
    assert SECRET not in err


def test_nonstd_huge_plain_str_is_capped(stderr_print, capsys):
    stderr_print(ReturnsHuge())
    err = capsys.readouterr().err
    assert len(err) < 70_000
    assert "truncated" in err


def test_nonstd_raising_str_never_raises(stderr_print, capsys):
    stderr_print(RaisesBase())  # must not raise
    assert SECRET not in capsys.readouterr().err


def test_nonstd_healthy_values_unchanged(stderr_print, capsys):
    stderr_print(None)
    stderr_print(42)
    assert capsys.readouterr().err == "None\n42\n"
