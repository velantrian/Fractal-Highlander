"""layers/l2_semantic hostile attribute reads must fail closed, not leak.

Probed 2026-12-17 (HOLES=6/9): a graphiti object whose ``driver`` or
``build_communities`` property raises KeyboardInterrupt/SystemExit/
RuntimeError escaped both L2 entry points verbatim with its secret
message. Those reads are synchronous and sit outside bounded_await,
so its BaseException conversion never ran. _safe_getattr treats a
raising attribute as absent: context fails closed ("driver not
found"), build refuses with a clean TypeError. Honest attributes
unchanged. Sync reads, no await point: no genuine cancellation is
swallowed.
"""
import asyncio

import pytest

from layers.l2_semantic import (
    get_l2_semantic_context_with_sources,
    trigger_community_build,
)

SECRET = "bolt://user:SECRET@host"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError]


@pytest.mark.parametrize("exc_type", EXCS)
def test_hostile_driver_property_fails_closed(exc_type):
    class Hostile:
        @property
        def driver(self):
            raise exc_type(SECRET)

        @property
        def _driver(self):
            raise exc_type(SECRET)

    text, sources = asyncio.run(
        get_l2_semantic_context_with_sources(Hostile(), "Velan"))
    assert sources == []
    assert SECRET not in text


@pytest.mark.parametrize("exc_type", EXCS)
def test_hostile_build_property_refused_cleanly(exc_type):
    class Hostile:
        @property
        def build_communities(self):
            raise exc_type(SECRET)

    with pytest.raises(TypeError) as caught:
        asyncio.run(trigger_community_build(Hostile()))
    assert SECRET not in str(caught.value)


def test_honest_paths_unchanged():
    class NoDriver:
        driver = None

    text, sources = asyncio.run(
        get_l2_semantic_context_with_sources(NoDriver(), "Velan"))
    assert sources == [] and "not found" in text

    class GoodBuild:
        async def build_communities(self):
            return None

    assert asyncio.run(trigger_community_build(GoodBuild())) is None
