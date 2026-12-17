"""Benchmark invisible-twin run_id, forged stats and hang hardening.

A braille-blank/private-use/noncharacter suffix on run_id used to mint a
parallel ``benchmark-x<invisible>`` group rendering as ``benchmark-x``;
a str subclass with a lying strip() swapped the identity outright; a hung
operation hung the whole benchmark; 10**400 crashed summarize/_fmt with
OverflowError instead of a clean verdict.
"""

import asyncio

import pytest

from benchmarks.benchmark import benchmark_operations, print_report, summarize_times


class FakeGraphiti:
    def __init__(self, hang=False):
        self.calls = []
        self.hang = hang

    async def add_episode(self, **kwargs):
        self.calls.append(("add", kwargs))
        if self.hang:
            await asyncio.sleep(60)
        # A real add returns a result object; None is now (honestly) an
        # EmptyAddResult error, and an empty search an EmptySearchResult.
        return object()

    async def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        if self.hang:
            await asyncio.sleep(60)
        return [object()]


INVISIBLE_SUFFIXES = ["\u2800", "\ue000", "\ufffe", "\u115f", "\ufffc", "\u034f", "\ufe0f"]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_invisible_suffix_run_id_refused_before_write(suffix):
    fake = FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(benchmark_operations(fake, iterations=1, run_id="x" + suffix))
    assert fake.calls == []


@pytest.mark.parametrize("run_id", ["\u2800", "\u0301", "!!!", "\uff58", "cafe\u0301",
                                    "x\u00a0y", "x\u200by", ""])
def test_invisible_or_twin_run_id_refused(run_id):
    fake = FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(benchmark_operations(fake, iterations=1, run_id=run_id))
    assert fake.calls == []


def test_str_subclass_lying_strip_refused():
    class Lying(str):
        def strip(self):
            return "personal"

    fake = FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(benchmark_operations(fake, iterations=1, run_id=Lying("zzz")))
    assert fake.calls == []


@pytest.mark.parametrize("run_id,group", [("run42", "benchmark-run42"),
                                          ("  run-1_2  ", "benchmark-run-1_2"),
                                          ("caf\u00e9", "benchmark-caf\u00e9"),
                                          ("\u0412\u0435\u043b\u0430\u043d", "benchmark-\u0412\u0435\u043b\u0430\u043d")])
def test_honest_run_ids_still_work(run_id, group):
    fake = FakeGraphiti()
    results = asyncio.run(benchmark_operations(fake, iterations=1, run_id=run_id))
    assert results["group_id"] == group
    assert results["add_episode"]["count"] == 1


def test_hung_operation_counts_timeout_not_hang():
    fake = FakeGraphiti(hang=True)
    results = asyncio.run(
        benchmark_operations(fake, iterations=1, run_id="h1", timeout_s=0.05)
    )
    assert results["add_episode"]["count"] == 0
    assert results["add_episode"]["error_types"] == ["TimeoutError"]
    assert results["search"]["errors"] == 2


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "5", 10**400])
def test_timeout_validated_before_write(bad):
    fake = FakeGraphiti()
    with pytest.raises((TypeError, ValueError)):
        asyncio.run(benchmark_operations(fake, iterations=1, run_id="t1", timeout_s=bad))
    assert fake.calls == []


def test_summarize_huge_and_subclass_numbers():
    with pytest.raises(ValueError):
        summarize_times([10**400])
    with pytest.raises(TypeError):
        summarize_times([type("F", (float,), {})(1.5)])
    with pytest.raises(ValueError):
        summarize_times([1.0], errors=10**30)
    assert summarize_times([1, 2.5])["count"] == 2


def _stats(**over):
    base = {"count": 1, "errors": 1, "avg_ms": 1.0, "median_ms": 1.0,
            "p95_ms": 1.0, "max_ms": 1.0, "min_ms": 1.0,
            "error_types": ["TimeoutError"]}
    base.update(over)
    return base


def test_report_invisible_group_and_error_types_not_printed(capsys):
    results = {"group_id": "benchmark-x\u2800",
               "add_episode": _stats(error_types=["Timeout\u2800Error", "\u2800"]),
               "search": _stats()}
    asyncio.run(print_report(results))
    out = capsys.readouterr().out
    assert "\u2800" not in out
    assert "Isolated group: unknown" in out
    assert "TimeoutError" in out  # honest section still shown


def test_report_huge_avg_is_clean_value_error():
    results = {"group_id": "benchmark-x", "add_episode": _stats(avg_ms=10**400),
               "search": _stats()}
    with pytest.raises(ValueError):
        asyncio.run(print_report(results))
