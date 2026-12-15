"""Process-local registry for best-effort background tasks.

All application-created asyncio tasks go through this module so shutdown can
wait for or cancel them deterministically instead of leaving orphaned writes.

The registry is deliberately small, but its shutdown contract is strict:

* tasks spawned by other background tasks while draining are included;
* after the drain timeout, cancellation itself is bounded by a grace period,
  so a task that ignores ``CancelledError`` cannot hang shutdown forever;
* unhandled background exceptions are logged (by task category, without the
  identifier suffix used in task names) instead of surfacing only as an
  unretrieved-exception warning at garbage-collection time.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import unicodedata
from collections import Counter
from collections.abc import Coroutine
from typing import Any

from core.text_utils import is_mixed_script_identifier

logger = logging.getLogger(__name__)
_tasks: set[asyncio.Task[Any]] = set()

MAX_TASK_NAME_CHARS = 160
CANCEL_GRACE_SECONDS = 5.0
DEFAULT_CANCEL_GRACE_SECONDS = CANCEL_GRACE_SECONDS
# Shutdown waits are bounded: a finite-but-astronomical timeout (1e308)
# would otherwise hang shutdown effectively forever.
MAX_DRAIN_SECONDS = 3600.0
# A spawn flood must not grow the registry (and memory) without bound.
MAX_PENDING_TASKS = 10_000


def _validate_seconds(name: str, value: float) -> float:
    # Exact types only: an int/float subclass can lie in __float__ and
    # shrink a huge timeout to a passing value (drain then cancels live
    # work early), and float(10**400) raises OverflowError, not the
    # documented ValueError. Compare before converting so huge ints are
    # refused by range, never by conversion crash.
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a finite number of seconds")
    if value < 0 or value > MAX_DRAIN_SECONDS or not math.isfinite(value):
        raise ValueError(
            f"{name} must be a finite number of seconds in [0, {MAX_DRAIN_SECONDS}]"
        )
    return float(value)


def _clean_label(text: str) -> str:
    # Bounded plain copy first: a str subclass can override
    # __getitem__/__iter__ so the "bounded" slice returns megabytes or
    # iterates forever, hanging spawn() and the done-callback log path.
    # Slicing through str.__getitem__ reads the real stored characters.
    plain = str.__getitem__(text, slice(0, MAX_TASK_NAME_CHARS * 4))
    # NFC so a decomposed twin cannot mint a second visual category.
    plain = unicodedata.normalize("NFC", plain)
    # Control/format/surrogate/line-separator chars (incl. bidi overrides
    # and zero-width marks) become "_" so a name cannot forge or visually
    # reorder log lines.
    cleaned = "".join(
        "_" if unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") else char
        for char in plain
    )[:MAX_TASK_NAME_CHARS]
    if is_mixed_script_identifier(cleaned):
        # A Cyrillic а inside "task" would spoof another category in
        # logs; pure single-script names (incl. pure Cyrillic) are kept.
        cleaned = "".join(
            "_" if ord(char) > 127 and char.isalpha() else char
            for char in cleaned
        )
    return cleaned


def _sanitize_name(name: str | None) -> str | None:
    if name is None:
        return None
    if not isinstance(name, str):
        raise TypeError("task name must be a string or None")
    return _clean_label(name) or "background-task"


def _category(task: asyncio.Task[Any]) -> str:
    """Diagnostic category without identifier suffixes such as user/answer IDs."""
    # Names can be replaced via task.set_name() after spawn, so the label
    # is re-cleaned here before it reaches a log line.
    return _clean_label(task.get_name().split(":", 1)[0]) or "background-task"


def _categories(tasks: set[asyncio.Task[Any]]) -> str:
    counts = Counter(_category(task) for task in tasks)
    return ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))


def _on_done(task: asyncio.Task[Any]) -> None:
    _tasks.discard(task)
    if task.cancelled():
        return
    exception = task.exception()
    if exception is not None:
        # Retrieving the exception here does not hide it from a caller that
        # later awaits the task; it only prevents silent loss when nobody does.
        # Type only: exception text/tracebacks can carry user content or
        # secrets into logs; the awaiting caller still sees the full error.
        # __name__ is assignable ("Boom\nFORGED category=admin"), so the
        # error type goes through the same label cleaning as the category.
        error_type = type(exception).__name__
        logger.error(
            "Background task failed: category=%s error_type=%s",
            _category(task),
            _clean_label(error_type).replace(" ", "_")
            if isinstance(error_type, str)
            else "Exception",
        )


def _prune_dead() -> None:
    """Drop tasks that can never report back.

    A task whose loop was closed while pending never runs its done
    callback; without pruning it would leak in the registry forever and
    pending_count()/drain() would report it as live work indefinitely.
    """
    dead = {
        task
        for task in _tasks
        if task.done() or task.get_loop().is_closed()
    }
    if dead:
        _tasks.difference_update(dead)
        stranded = {task for task in dead if not task.done()}
        if stranded:
            logger.warning(
                "Dropped %d background tasks stranded on a closed event loop: %s",
                len(stranded),
                _categories(stranded),
            )


def spawn(coro: Coroutine[Any, Any, Any], *, name: str | None = None) -> asyncio.Task[Any]:
    try:
        if not inspect.iscoroutine(coro):
            raise TypeError("spawn() requires a coroutine object")
        _prune_dead()
        if len(_tasks) >= MAX_PENDING_TASKS:
            raise RuntimeError(
                f"background task registry is full ({MAX_PENDING_TASKS} pending)"
            )
        task = asyncio.create_task(coro, name=_sanitize_name(name))
    except BaseException:
        # A coroutine that never became a task must be closed explicitly;
        # otherwise Python reports it later as never awaited and the caller
        # cannot tell whether any background work was accepted.
        close = getattr(coro, "close", None)
        if callable(close):
            try:
                close()
            except BaseException:  # noqa: BLE001 - preserve the spawn failure
                # Even KeyboardInterrupt from a hostile close() must not
                # mask why spawn() refused the work.
                logger.debug("Failed to close unspawned coroutine", exc_info=True)
        raise
    _tasks.add(task)
    task.add_done_callback(_on_done)
    return task


def _pending(loop: asyncio.AbstractEventLoop | None = None) -> set[asyncio.Task[Any]]:
    _prune_dead()
    return {
        task
        for task in _tasks
        if not task.done() and (loop is None or task.get_loop() is loop)
    }


def pending_count() -> int:
    """Pending tasks on the running loop, or all loops outside async code."""
    try:
        loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    return len(_pending(loop))


async def drain(
    timeout: float = 30.0,
    *,
    cancel_grace: float | None = None,
) -> tuple[int, int]:
    """Wait for registered tasks on this loop, then cancel what remains.

    Returns ``(finished, forced)`` where ``forced`` counts tasks that had to
    be cancelled after ``timeout`` plus any still unresolved after the
    bounded ``cancel_grace`` period. Tasks belonging to another event loop
    are never awaited or cancelled from here.
    """
    timeout_seconds = _validate_seconds("timeout", timeout)
    grace_seconds = _validate_seconds(
        "cancel_grace",
        CANCEL_GRACE_SECONDS if cancel_grace is None else cancel_grace,
    )
    loop = asyncio.get_running_loop()
    observed: set[asyncio.Task[Any]] = set()
    forced: set[asyncio.Task[Any]] = set()

    deadline = loop.time() + timeout_seconds
    while True:
        pending = _pending(loop)
        observed.update(pending)
        if not pending:
            break
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        done, _ = await asyncio.wait(pending, timeout=remaining)
        observed.update(done)
        # Loop again rather than trusting the first snapshot: a finishing
        # task may have spawned follow-up background work (for example a
        # verifier or persistence step) that shutdown must also account for.

    pending = _pending(loop)
    observed.update(pending)
    if pending:
        logger.warning(
            "Cancelling %d background tasks after %.3fs: %s",
            len(pending),
            timeout_seconds,
            _categories(pending),
        )
        grace_deadline = loop.time() + grace_seconds
        while True:
            pending = _pending(loop)
            observed.update(pending)
            if not pending:
                break
            for task in pending:
                if task not in forced:
                    forced.add(task)
                    task.cancel()
            remaining = grace_deadline - loop.time()
            if remaining <= 0:
                break
            done, _ = await asyncio.wait(pending, timeout=remaining)
            observed.update(done)
            # Cleanup code may spawn children too; the next iteration cancels
            # those as well instead of letting them escape shutdown.

    unresolved = _pending(loop)
    observed.update(unresolved)
    for task in unresolved:
        # A child can appear after the last grace wait; at least deliver the
        # cancellation signal even though shutdown no longer waits for it.
        if task not in forced:
            forced.add(task)
            task.cancel()
    if unresolved:
        logger.error(
            "Background tasks still pending after %.3fs cancellation grace: %s",
            grace_seconds,
            _categories(unresolved),
        )

    other_loop_pending = {
        task for task in _pending() if task.get_loop() is not loop
    }
    if other_loop_pending:
        logger.warning(
            "Drain ignored %d background tasks owned by another event loop: %s",
            len(other_loop_pending),
            _categories(other_loop_pending),
        )

    finished = sum(1 for task in observed if task.done() and task not in forced)
    return finished, len(forced | unresolved)
