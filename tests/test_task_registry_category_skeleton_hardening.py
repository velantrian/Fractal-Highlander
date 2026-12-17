"""Category counts must not split visual twins (2026-12-16 probe)."""
import asyncio

import pytest

from core.task_registry import _categories, _clean_label


async def _noop():
    pass


def _cats(*names):
    async def run():
        tasks = [asyncio.create_task(_noop(), name=n) for n in names]
        try:
            return _categories(set(tasks))
        finally:
            for t in tasks:
                t.cancel()
    return asyncio.run(run())


@pytest.mark.parametrize("a,b", [
    ("ace", "асе"), ("log1", "logl"), ("O0", "00"), ("B1", "В1"),
    ("verify", "Verify"), ("hou", "հօս"), ("ACE", "ᎪᏟᎬ"), ("l1", "ӏ1"),
    ("e1", "е1"), ("H1", "Η1"),
])
def test_twin_categories_count_once(a, b):
    out = _cats(a, b)
    assert out.count("=") == 1 and out.endswith("=2")


@pytest.mark.parametrize("a,b", [
    ("s5", "55"), ("z2", "22"), ("burn", "bum"), ("задача", "task"),
    ("verify", "persist"),
])
def test_distinct_categories_stay_distinct(a, b):
    out = _cats(a, b)
    assert out.count("=") == 2 and "=1" in out


def test_singleton_twin_shaped_category_verbatim():
    assert _cats("log1") == "log1=1"
    assert _cats("асе") == "асе=1"
    assert _clean_label("задача") == "задача"


def test_pipe_and_nd_twins_degrade():
    assert _clean_label("a|b") == "a|b"
    assert _clean_label("a¦b") == "a_b"
    assert _clean_label("owner1") == "owner1"
    assert _clean_label("owner١") == "owner_"
    assert _clean_label("café") == "café"
