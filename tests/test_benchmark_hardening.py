"""Benchmark must measure an isolated group, not pollute real memory."""

import asyncio
import subprocess
import sys

import pytest

from benchmarks.benchmark import (
    MAX_ITERATIONS,
    benchmark_operations,
    print_report,
    run_benchmark,
    summarize_times,
)


class FakeGraphiti:
    def __init__(self, fail_add=0, fail_search=0):
        self.calls = []
        self.fail_add = fail_add
        self.fail_search = fail_search

    async def add_episode(self, **kwargs):
        self.calls.append(("add", kwargs))
        if self.fail_add:
            self.fail_add -= 1
            raise RuntimeError("boom with secret detail")
        return object()

    async def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        if self.fail_search:
            self.fail_search -= 1
            raise TimeoutError("slow")
        # Written episodes are visible: an empty search is now (honestly)
        # an EmptySearchResult error, not a timed success.
        return [object()]


def test_writes_and_search_stay_in_isolated_group():
    fake = FakeGraphiti()
    results = asyncio.run(benchmark_operations(fake, iterations=3, run_id="run42"))
    assert results["group_id"] == "benchmark-run42"
    adds = [c for c in fake.calls if c[0] == "add"]
    searches = [c for c in fake.calls if c[0] == "search"]
    assert len(adds) == 3 and len(searches) == 6
    for _, kwargs in adds:
        assert kwargs["group_id"] == "benchmark-run42"
        assert kwargs["reference_time"].tzinfo is not None  # required by Graphiti
        assert "run42" in kwargs["name"]
    for _, query, kwargs in searches:
        assert kwargs["group_ids"] == ["benchmark-run42"]
        assert "run42" in query  # searches its own token, not the whole graph
    assert results["add_episode"]["count"] == 3
    assert results["search"]["count"] == 6


def test_iterations_validated_before_any_write():
    for bad, exc in [(0, ValueError), (-1, ValueError), (MAX_ITERATIONS + 1, ValueError),
                     (True, TypeError), (1.5, TypeError), ("3", TypeError), (None, TypeError)]:
        fake = FakeGraphiti()
        with pytest.raises(exc):
            asyncio.run(benchmark_operations(fake, iterations=bad))
        assert fake.calls == []
    with pytest.raises(ValueError):
        asyncio.run(run_benchmark(iterations=0))  # fails before graph access


def test_failures_counted_not_averaged_and_all_fail_is_none():
    fake = FakeGraphiti(fail_add=1, fail_search=2)
    results = asyncio.run(benchmark_operations(fake, iterations=2, run_id="f1"))
    assert results["add_episode"]["count"] == 1
    assert results["add_episode"]["errors"] == 1
    assert results["add_episode"]["error_types"] == ["RuntimeError"]
    assert results["search"]["errors"] == 2

    dead = FakeGraphiti(fail_add=99, fail_search=99)
    results = asyncio.run(benchmark_operations(dead, iterations=2, run_id="f2"))
    assert results["add_episode"]["count"] == 0
    assert results["add_episode"]["avg_ms"] is None  # not a fake 0.0 success


def test_summarize_p95_nearest_rank_and_validation():
    stats = summarize_times(list(range(1, 21)))  # 1..20
    assert stats["p95_ms"] == 19.0
    assert summarize_times([5.0])["p95_ms"] == 5.0
    assert summarize_times([])["avg_ms"] is None
    for bad in ([-1.0], [float("nan")], [float("inf")], [True], ["5"]):
        with pytest.raises((TypeError, ValueError)):
            summarize_times(bad)


def test_report_handles_failures_and_rejects_malformed(capsys):
    fake = FakeGraphiti(fail_add=99, fail_search=99)
    results = asyncio.run(benchmark_operations(fake, iterations=1, run_id="r1"))
    asyncio.run(print_report(results))
    out = capsys.readouterr().out
    assert "benchmark-r1" in out and "n/a" in out and "Errors:" in out
    assert "secret detail" not in out  # error types only, never raw messages
    with pytest.raises((TypeError, ValueError)):
        asyncio.run(print_report({}))
    with pytest.raises(TypeError):
        asyncio.run(print_report("nope"))


def test_import_does_not_pull_core():
    code = (
        "import sys; sys.path.insert(0, '.');"
        "import benchmarks.benchmark;"
        "assert 'core' not in sys.modules, 'benchmark import pulled in core';"
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
