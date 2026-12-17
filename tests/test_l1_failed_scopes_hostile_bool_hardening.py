"""L1 failed_scopes hostile __bool__ / config BaseException hardening.

Probed 2026-12-17 (HOLES=7/11): ``elif failed:`` consulted a list/tuple
subclass __bool__ — KeyboardInterrupt/SystemExit+secret escaped
verbatim, a lying False hid a failed scope and the partial search
rendered complete; the failed list was walked unbounded although at
most 8 names show; _allowed_group_ids caught only Exception, so a
hostile config property raising BaseException escaped.
"""
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1

SECRET = "SECRET-LEAK-42"


async def _run(monkeypatch, failed):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            return NS(episodes=[], failed_scopes=failed, truncated=False)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")
    return await l1.get_l1_context(NS(), "ctx", hours_back=24)


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, RuntimeError])
async def test_hostile_bool_does_not_escape(monkeypatch, exc):
    class Evil(list):
        def __bool__(self):
            raise exc(SECRET)

    out = await _run(monkeypatch, Evil([123]))
    assert SECRET not in out
    assert "Partial recent context" in out


@pytest.mark.asyncio
@pytest.mark.parametrize("base", [list, tuple])
async def test_lying_bool_false_still_partial(monkeypatch, base):
    class Liar(base):
        def __bool__(self):
            return False

    out = await _run(monkeypatch, Liar([123]))
    assert "Partial recent context" in out


@pytest.mark.asyncio
async def test_honest_names_and_empty_unchanged(monkeypatch):
    out = await _run(monkeypatch, ["personal", "project"])
    assert "personal" in out and "project" in out
    out = await _run(monkeypatch, [])
    assert "Partial" not in out


@pytest.mark.asyncio
async def test_huge_failed_list_bounded(monkeypatch):
    import time

    t0 = time.perf_counter()
    out = await _run(monkeypatch, [123] * 2_000_000)
    assert time.perf_counter() - t0 < 0.5
    assert "Partial recent context" in out


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, RuntimeError])
def test_hostile_config_property_fails_closed(monkeypatch, exc):
    class Mem:
        @property
        def personal_group_id(self):
            raise exc(SECRET)

    monkeypatch.setattr(l1, "get_config", lambda: NS(memory=Mem()))
    assert l1._allowed_group_ids() == set()
