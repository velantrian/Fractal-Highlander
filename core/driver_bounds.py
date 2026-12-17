"""Bounded driver calls: a timeout must actually bound the caller.

``asyncio.wait_for`` does not guarantee that (2026-12-16 probe): a driver
coroutine that swallows ``CancelledError`` and loops hangs ``wait_for``
forever, and one that swallows it and returns a value has that forged
success handed back as if it had answered in time. Both break the
fast-answer-plus-background-check contract: the caller must get its
honest timeout, and whatever the abandoned call does later is discarded,
never attested.

The awaitable itself is untrusted too (2026-12-16 probe): a Future/Task
subclass with forged ``done()``/``result()`` attested a success that
never happened, forged ``exception()``/``add_done_callback()`` leaked
secrets on the timeout/cancel paths and masked outer cancellation, and
a hostile ``close`` masked the invalid-timeout ``ValueError``. So the
awaitable is only ever *awaited*, inside our own exact ``Task``; every
``done``/``result``/``exception``/``cancel``/callback call lands on that
task, never on the driver's object. A Future/Task *subclass* is refused
outright: even awaiting one lets its ``add_done_callback`` forge/throw
inside the task machinery's wakeup registration. Exact Future/Task and
plain coroutines (what every caller passes) are unaffected. A driver-raised ``TimeoutError``
likewise must not masquerade as budget expiry (same rule as a
self-cancelled driver). A driver-raised ``KeyboardInterrupt`` /
``SystemExit`` / ``GeneratorExit`` is worse (2026-12-16 probe):
asyncio re-raises the first two out of the task step, so the caller
saw a forged ``CancelledError`` and the secret-carrying exception
then killed the process at loop shutdown, bypassing every caller's
``except Exception``; ``GeneratorExit`` propagated verbatim. All
three -- and any other ``BaseException`` subclass, which propagated
verbatim with its message (2026-12-17 probe) -- are converted to a
plain ``RuntimeError`` inside our task. Honest ``Exception`` and
``CancelledError`` pass through unchanged.
Tradeoff: a genuine Ctrl+C delivered while driver code runs
synchronously is converted too — outer cancellation via
``task.cancel()`` (``CancelledError`` at an await point) is
unaffected, and an untrusted driver must not own process death.
Refusal paths dispose of the awaitable too (2026-12-17 probe): an
invalid timeout or an untrusted future subclass must not leave an
exact Task/Future running unattended to raise an unretrieved
secret-carrying exception, and the caller's ``cancelling()`` count
is snapshotted at entry so a survived earlier cancellation cannot
make a self-cancelling driver look like fresh outer cancellation.

The abandoned task cannot be killed from here — it may still land a
write the caller was told timed out, and a cancellation-swallowing one
can delay event-loop shutdown. Callers that mutate must therefore
treat a timeout as "unknown, reconcile" (read receipts delete the
possibly-created node by its random id), not as "did not happen".
"""
from __future__ import annotations

import asyncio
import math
import types

from core.text_utils import safe_type_name

# Longest legitimate caller budget is 180s; an hour is generous headroom
# while keeping absurd values (1e308, 10**400) out of the loop timers.
_MAX_TIMEOUT_SECONDS = 3600.0


def _consume(task) -> None:
    # Retrieve the abandoned task's exception so the loop does not log
    # "exception was never retrieved" for a call nobody is waiting on.
    # Never raise: this runs as a done-callback, where a throw lands in
    # the loop exception handler. Unbound base-class calls so even a
    # subclassed task cannot forge cancelled()/exception().
    try:
        if isinstance(task, asyncio.Task):
            if not asyncio.Task.cancelled(task):
                asyncio.Task.exception(task)
        elif not asyncio.Future.cancelled(task):
            asyncio.Future.exception(task)
    except BaseException:
        pass


def _dispose(awaitable) -> None:
    # Refusal paths must not leak the awaitable either (2026-12-17
    # probe): an exact Task/Future left running after an invalid
    # timeout later raised a secret-carrying exception nobody
    # retrieved, and a pending Future leaked outright. Dispose only
    # through unbound base-class methods (a subclass override cannot
    # throw or forge), consume whatever it eventually raises, and
    # never touch a hostile custom awaitable/close.
    try:
        if type(awaitable) is types.CoroutineType:
            awaitable.close()  # do not leak an un-awaited coroutine
        elif isinstance(awaitable, asyncio.Task):
            if awaitable is not asyncio.current_task():
                asyncio.Task.cancel(awaitable)
            asyncio.Task.add_done_callback(awaitable, _consume)
        elif isinstance(awaitable, asyncio.Future):
            asyncio.Future.cancel(awaitable)
            asyncio.Future.add_done_callback(awaitable, _consume)
    except BaseException:
        pass


async def bounded_await(awaitable, timeout: float):
    """Await ``awaitable`` for at most ``timeout`` seconds (+ a short
    cancellation grace). Raises ``TimeoutError`` on expiry even if the
    call swallows cancellation and later returns; outer cancellation
    still propagates at once."""
    seconds = None
    if type(timeout) in (int, float):
        try:
            seconds = float(timeout)
        except OverflowError:  # e.g. 10**400
            seconds = None
    # Snapshot the caller's cancellation count at entry: cancelling()
    # counts every request ever made, so a caller that survived an
    # earlier cancellation still reads >0 (2026-12-17 probe) and a
    # self-cancelling driver then masqueraded as fresh outer
    # cancellation. Only an increase during this call is outer.
    current = asyncio.current_task()
    entry_cancelling = current.cancelling() if current is not None else 0
    if (seconds is None or not math.isfinite(seconds)
            or not 0 < seconds <= _MAX_TIMEOUT_SECONDS):
        _dispose(awaitable)
        raise ValueError("timeout must be a finite positive number")

    if isinstance(awaitable, asyncio.Future) and type(awaitable) not in (
            asyncio.Future, asyncio.Task):
        # Refuse the subclass; cancel the underlying work via the
        # unbound base-class method so its overrides cannot throw or
        # fake the cancellation, consume its eventual exception, and
        # attest nothing.
        _dispose(awaitable)
        raise RuntimeError("driver call returned an untrusted future type")

    async def _run():
        try:
            return await awaitable
        except asyncio.CancelledError:
            raise
        except Exception:
            raise
        except BaseException as exc:
            # KeyboardInterrupt/SystemExit/GeneratorExit -- and any
            # other BaseException subclass (probed 2026-12-17: a custom
            # one propagated verbatim). Never let the driver kill the
            # process, forge outer cancellation, or bypass every
            # caller's ``except Exception``; the message may carry
            # secrets.
            raise RuntimeError(
                f"driver call raised {safe_type_name(exc)}") from None

    task = asyncio.ensure_future(_run())  # exact Task, ours
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
        if task not in done:
            task.cancel()
            # Short grace for an honest call to settle its cancellation
            # (reduces late-landing writes); a swallowing call is then
            # abandoned, and its result is discarded either way.
            done, _ = await asyncio.wait(
                {task}, timeout=min(1.0, seconds / 10))
            if task not in done:
                task.add_done_callback(_consume)
            else:
                _consume(task)  # consume, never attest
            raise TimeoutError("driver call timed out")
    except asyncio.CancelledError:
        task.cancel()
        task.add_done_callback(_consume)
        raise
    try:
        return task.result()
    except asyncio.CancelledError:
        # The driver cancelled itself; that is not the caller being
        # cancelled and must not masquerade as outer cancellation.
        # Only a cancellation requested during this call (count above
        # the entry snapshot) is genuinely outer.
        current = asyncio.current_task()
        if current is not None and current.cancelling() > entry_cancelling:
            raise
        raise RuntimeError("driver call cancelled") from None
    except TimeoutError:
        # The driver raised TimeoutError inside the budget; that is a
        # driver error (its message may carry secrets), not proof the
        # budget expired. Only the raise above attests a real timeout.
        raise RuntimeError("driver call raised TimeoutError") from None
