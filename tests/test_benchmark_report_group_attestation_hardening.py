"""Report must attest the isolated group, not print a twin/mismatch.

The printed group_id is the erasure handle for retained synthetic
episodes. A clean-looking but wrong label (skeleton twin, case twin,
Cyrillic homoglyph, or a non-benchmark group like "personal") used to
print as the isolated group and misdirect removal to another partition.
"""

import asyncio

import pytest

from benchmarks.benchmark import print_report


def _stats():
    return {"count": 1, "errors": 0, "avg_ms": 5.0, "median_ms": 5.0,
            "p95_ms": 5.0, "max_ms": 5.0, "min_ms": 5.0}


def _report(capsys, **over):
    results = {"run_id": "run1", "group_id": "benchmark-run1",
               "add_episode": _stats(), "search": _stats()}
    results.update(over)
    asyncio.run(print_report(results))
    return capsys.readouterr().out


def test_honest_group_printed(capsys):
    assert "Isolated group: benchmark-run1" in _report(capsys)


@pytest.mark.parametrize("group_id", [
    "benchmark-runl",          # 1/l skeleton twin
    "benchmark-RUN1",          # case twin
    "benchmark-run0",          # different run
    "personal",                # non-benchmark partition
    "benchmark-café",          # accented mismatch
    "benchmark-",              # empty suffix
    "benchmark-run1 ",         # padded
    " benchmark-run1",
])
def test_mismatched_group_not_printed(capsys, group_id):
    out = _report(capsys, group_id=group_id)
    assert "Isolated group: unknown" in out
    if group_id.strip():
        assert group_id.strip() not in out.split("Isolated group:")[1]


def test_cyrillic_homoglyph_group_not_printed(capsys):
    out = _report(capsys, run_id="ace",
                  group_id="benchmark-асе")
    assert "Isolated group: unknown" in out


def test_dirty_run_id_group_not_printed(capsys):
    out = _report(capsys, run_id="run 1", group_id="benchmark-run 1")
    assert "Isolated group: unknown" in out


def test_legacy_without_run_id_needs_prefix_and_clean_suffix(capsys):
    out = _report(capsys, run_id=None, group_id="benchmark-x1")
    assert "Isolated group: benchmark-x1" in out
    out = _report(capsys, run_id=None, group_id="personal")
    assert "Isolated group: unknown" in out
    out = _report(capsys, run_id=None, group_id="benchmark-")
    assert "Isolated group: unknown" in out
    out = _report(capsys, run_id=None, group_id="benchmark-x y")
    assert "Isolated group: unknown" in out
