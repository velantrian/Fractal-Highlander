"""L1 hostile isinstance: __class__ must attest nothing.

Probed 2026-12-17 (HOLES=20/30): a hostile __class__ property raising
BaseException escaped verbatim (secret included) through every raw
isinstance site in layers/l1_consolidation, a spoofed __class__ == str
crashed the unbound base-class read, and result properties / a dying
episode iterator raising KeyboardInterrupt/SystemExit escaped instead
of degrading to named partial context.
"""
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1

SECRET = "SECRET-MARKER-0900"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


async def _run(monkeypatch, result):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            return result

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")
    monkeypatch.setattr(l1, "_allowed_group_ids", lambda: set())
    return await l1.get_l1_context(NS(), "recent fact query", hours_back=24)


def _res(failed=None, truncated=False, episodes=None):
    return NS(failed_scopes=failed, truncated=truncated,
              episodes=[] if episodes is None else episodes)


@pytest.mark.parametrize("exc", EXCS)
def test_plain_capped_hostile_class_refused(exc):
    assert l1._plain_capped(_hostile(exc), 10) is None


def test_plain_capped_spoof_and_honest_subclass():
    assert l1._plain_capped(_spoof(str), 10) is None

    class MyStr(str):
        pass

    assert l1._plain_capped(MyStr("abc"), 10) == "abc"


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_hostile_failed_and_episodes_partial(monkeypatch, exc):
    out = await _run(monkeypatch, _res(failed=_hostile(exc)))
    assert "Partial" in out and SECRET not in out
    out = await _run(monkeypatch, _res(episodes=_hostile(exc)))
    assert "Partial" in out and SECRET not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [list, tuple])
async def test_spoofed_failed_partial(monkeypatch, cls):
    out = await _run(monkeypatch, _res(failed=_spoof(cls)))
    assert "Partial" in out


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["failed_scopes", "truncated", "episodes"])
@pytest.mark.parametrize("exc", EXCS)
async def test_result_property_baseexception_partial(monkeypatch, field, exc):
    class R:
        failed_scopes = None
        truncated = False
        episodes = []

    def getter(self, _exc=exc):
        raise _exc(SECRET)

    setattr(R, field, property(getter))
    out = await _run(monkeypatch, R())
    assert "Partial" in out and SECRET not in out


@pytest.mark.asyncio
async def test_dying_iterator_and_hostile_iter_partial(monkeypatch):
    def dying():
        yield {"content": "honest fact", "created_at": None}
        raise KeyboardInterrupt(SECRET)

    out = await _run(monkeypatch, _res(episodes=dying()))
    assert "Partial" in out and SECRET not in out

    class HostileIter:
        def __iter__(self):
            raise SystemExit(SECRET)

    out = await _run(monkeypatch, _res(episodes=HostileIter()))
    assert "Partial" in out and SECRET not in out


@pytest.mark.asyncio
async def test_honest_paths_unchanged(monkeypatch):
    out = await _run(monkeypatch, _res(failed=["personal"]))
    assert "scopes not searched: personal" in out

    class MyList(list):
        pass

    out = await _run(monkeypatch, _res(episodes=MyList([])))
    assert "No recent matching episodes found." in out
    assert "Partial" not in out
