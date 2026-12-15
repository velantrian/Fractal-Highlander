"""Background-task registry: bounded shutdown, no silent failures."""

import asyncio
import logging
import time

import pytest

from core.task_registry import MAX_TASK_NAME_CHARS, drain, pending_count, spawn


@pytest.mark.asyncio
async def test_drain_includes_tasks_spawned_while_draining():
    async def child():
        await asyncio.sleep(0.05)

    async def parent():
        await asyncio.sleep(0.01)
        spawn(child(), name="probe-child")

    spawn(parent(), name="probe-parent")
    assert await drain(timeout=1.0) == (2, 0)
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_cancellation_grace_bounds_task_that_ignores_cancel():
    release = asyncio.Event()

    async def stubborn():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await release.wait()
            return "late"

    task = spawn(stubborn(), name="probe-stubborn")
    started = time.perf_counter()
    assert await drain(timeout=0.02, cancel_grace=0.03) == (0, 1)
    assert time.perf_counter() - started < 0.5
    assert pending_count() == 1  # honestly unresolved, not reported finished

    release.set()
    assert await task == "late"
    await asyncio.sleep(0)
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_child_spawned_during_cancellation_does_not_escape():
    async def child():
        await asyncio.sleep(10)

    async def parent():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            spawn(child(), name="probe-cleanup-child")

    spawn(parent(), name="probe-cleanup-parent")
    assert await drain(timeout=0.02, cancel_grace=0.2) == (0, 2)
    assert pending_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
        {"timeout": "1"},
        {"timeout": 0, "cancel_grace": -0.1},
        {"timeout": 0, "cancel_grace": float("inf")},
    ],
)
async def test_invalid_drain_bounds_rejected_without_cancelling(kwargs):
    async def sleeper():
        await asyncio.sleep(10)

    task = spawn(sleeper(), name="probe-invalid-bounds")
    with pytest.raises((TypeError, ValueError)):
        await drain(**kwargs)
    assert not task.done()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_background_exception_is_logged_by_category_only(caplog):
    async def boom():
        raise RuntimeError("probe failure")

    with caplog.at_level(logging.ERROR, logger="core.task_registry"):
        task = spawn(boom(), name="answer-verify:secret-answer-id")
        await asyncio.sleep(0.02)

    assert "Background task failed: category=answer-verify" in caplog.text
    assert "secret-answer-id" not in caplog.text
    assert pending_count() == 0
    # Logging does not consume the result for a caller that does await it.
    with pytest.raises(RuntimeError, match="probe failure"):
        await task


@pytest.mark.asyncio
async def test_task_name_is_bounded_and_single_line():
    async def sleeper():
        await asyncio.sleep(10)

    task = spawn(sleeper(), name="x" * 500 + "\nINJECT")
    assert len(task.get_name()) <= MAX_TASK_NAME_CHARS
    assert "\n" not in task.get_name()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_failed_spawn_closes_coroutine():
    async def orphan():
        return None

    coro = orphan()
    with pytest.raises(RuntimeError, match="no running event loop"):
        spawn(coro, name="probe-orphan")
    assert coro.cr_frame is None  # closed, not left "never awaited"


@pytest.mark.asyncio
async def test_invalid_name_closes_coroutine():
    async def orphan():
        return None

    coro = orphan()
    with pytest.raises(TypeError):
        spawn(coro, name=123)  # type: ignore[arg-type]
    assert coro.cr_frame is None
