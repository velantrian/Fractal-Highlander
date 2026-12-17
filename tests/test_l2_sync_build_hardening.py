"""layers/l2_semantic sync build() raise must fail closed, not leak.

Probed 2026-12-17 (HOLES=4/6): trigger_community_build called
build() synchronously before _bounded_build, so a build_communities
raising KeyboardInterrupt/SystemExit/custom BaseException/RuntimeError
before returning an awaitable escaped verbatim with its secret message,
bypassing the conversion bounded_await owns on the awaitable path.
The sync raise now becomes a plain RuntimeError (mirror
layers/l3_fractal._execute); no await point has run, so no genuine
cancellation is swallowed. Honest async build/failure unchanged, and
the single-flight lock is released after a refused start.
"""
import pytest

from layers.l2_semantic import trigger_community_build

SECRET = "SECRET-L2-SYNC-BUILD"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError, ValueError]


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_sync_build_raise_converted_clean(exc):
    class G:
        def build_communities(self):
            raise exc(SECRET)

    with pytest.raises(RuntimeError, match="could not be started") as ei:
        await trigger_community_build(G(), timeout_seconds=5)
    assert SECRET not in str(ei.value)


@pytest.mark.asyncio
async def test_lock_released_after_refused_start():
    class Bad:
        def build_communities(self):
            raise Boom(SECRET)

    class Ok:
        async def build_communities(self):
            return None

    with pytest.raises(RuntimeError):
        await trigger_community_build(Bad(), timeout_seconds=5)
    assert await trigger_community_build(Ok(), timeout_seconds=5) is None


@pytest.mark.asyncio
async def test_honest_async_failure_unchanged():
    class G:
        async def build_communities(self):
            raise ValueError("driver down")

    with pytest.raises(ValueError, match="driver down"):
        await trigger_community_build(G(), timeout_seconds=5)


@pytest.mark.asyncio
async def test_non_awaitable_return_refused():
    class G:
        def build_communities(self):
            return 42

    with pytest.raises(TypeError):
        await trigger_community_build(G(), timeout_seconds=5)
