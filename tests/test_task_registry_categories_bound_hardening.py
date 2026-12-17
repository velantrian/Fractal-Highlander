"""Shutdown category log must stay bounded under a spawn flood."""
import asyncio

from core import task_registry as tr


def _run(coro):
    return asyncio.run(coro)


def test_categories_log_bounded_and_rest_counted():
    async def main():
        async def noop():
            await asyncio.sleep(3600)
        tasks = {tr.spawn(noop(), name=f"cat{i:05d}" + "x" * 150)
                 for i in range(200)}
        try:
            out = tr._categories(tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert len(out) < 5000
        assert "+180 more categories (180 tasks)" in out
        assert out.count("=") == tr.MAX_CATEGORIES_LOGGED
    _run(main())


def test_largest_categories_shown_first():
    async def main():
        async def noop():
            await asyncio.sleep(3600)
        tasks = {tr.spawn(noop(), name="big") for _ in range(5)}
        tasks |= {tr.spawn(noop(), name=f"s{i:02d}") for i in range(30)}
        try:
            out = tr._categories(tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert out.startswith("big=5, ")
        assert "+11 more categories (11 tasks)" in out
    _run(main())


def test_small_category_set_unchanged():
    async def main():
        async def noop():
            await asyncio.sleep(3600)
        tasks = {tr.spawn(noop(), name=n) for n in ("beta", "alpha", "alpha")}
        try:
            assert tr._categories(tasks) == "alpha=2, beta=1"
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    _run(main())
