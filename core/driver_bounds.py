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

The module namespace itself is untrusted too (2026-12-17 probe,
HOLES=32/36): every helper, cap and builtin this module consulted
was a plain module global, so a planted ``asyncio``/``math``/
``types``/``safe_type_name``/``_MAX_TIMEOUT_SECONDS``, a forged
``_dispose``/``_consume``/``_isinstance_safe``, or even a planted
``float``/``type``/``ValueError`` in the module dict attested a
forged success or timeout, accepted an absurd budget, refused an
honest call, leaked the awaitable un-closed, or escaped as
``KeyboardInterrupt`` carrying a secret. So each function captures
the exact references it needs as default arguments at import time
and consults only those; reassigning a module global afterwards
attests nothing. Internal callers never pass the sealed defaults.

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

from core.cancellation import cancel_requests, note_outer_cancellation
from core.text_utils import safe_type_name

# Longest legitimate caller budget is 180s; an hour is generous headroom
# while keeping absurd values (1e308, 10**400) out of the loop timers.
_MAX_TIMEOUT_SECONDS = 3600.0



def _isinstance_safe(value, types, _isinstance=isinstance,
                     _BaseException=BaseException) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # bounded_await verbatim with its secret before the awaitable was
    # ever awaited (2026-12-17 probe: 4/19, valid-timeout path; the
    # _dispose/_consume sites were already wrapped). Sync pure
    # classification, no await point: a forged BaseException is just
    # "not a Future" -- the object is then only awaited inside our
    # exact Task, where _run converts any BaseException it raises.
    # A real Future/Task subclass still classifies True via its real
    # type, so the untrusted-subclass refusal below is unaffected.
    # Same mirror as core/dedupe_review and core/read_receipts.
    try:
        return _isinstance(value, types)
    except _BaseException:
        return False


def _consume(task, _Task=asyncio.Task, _Future=asyncio.Future,
             _task_cancelled=asyncio.Task.cancelled,
             _task_exception=asyncio.Task.exception,
             _future_cancelled=asyncio.Future.cancelled,
             _future_exception=asyncio.Future.exception,
             _isinstance_safe=_isinstance_safe,
             _BaseException=BaseException) -> None:
    # Retrieve the abandoned task's exception so the loop does not log
    # "exception was never retrieved" for a call nobody is waiting on.
    # Never raise: this runs as a done-callback, where a throw lands in
    # the loop exception handler. Unbound base-class calls so even a
    # subclassed task cannot forge cancelled()/exception().
    try:
        if _isinstance_safe(task, _Task):
            if not _task_cancelled(task):
                _task_exception(task)
        elif not _future_cancelled(task):
            _future_exception(task)
    except _BaseException:
        pass


def _dispose(awaitable, _CoroutineType=types.CoroutineType,
             _GeneratorType=types.GeneratorType,
             _coroutine_close=types.CoroutineType.close,
             _generator_close=types.GeneratorType.close,
             _Future=asyncio.Future, _Task=asyncio.Task,
             _future_get_loop=asyncio.Future.get_loop,
             _get_running_loop=asyncio.get_running_loop,
             _current_task=asyncio.current_task,
             _task_cancel=asyncio.Task.cancel,
             _task_add_done_callback=asyncio.Task.add_done_callback,
             _future_cancel=asyncio.Future.cancel,
             _future_add_done_callback=asyncio.Future.add_done_callback,
             _consume=_consume, _isinstance_safe=_isinstance_safe,
             _type=type, _BaseException=BaseException) -> None:
    # Refusal paths must not leak the awaitable either (2026-12-17
    # probe): an exact Task/Future left running after an invalid
    # timeout later raised a secret-carrying exception nobody
    # retrieved, and a pending Future leaked outright. Dispose only
    # through unbound base-class methods (a subclass override cannot
    # throw or forge), consume whatever it eventually raises, and
    # never touch a hostile custom awaitable/close.
    try:
        kind = _type(awaitable)
        if kind is _CoroutineType:
            # Exact builtin types only: close() cannot be forged, and a
            # types.coroutine generator leaked un-closed on refusal
            # paths (2026-12-17 probe) just like a plain coroutine.
            _coroutine_close(awaitable)  # do not leak an un-awaited coroutine
        elif kind is _GeneratorType:
            _generator_close(awaitable)
        elif _isinstance_safe(awaitable, _Future) and (
                _future_get_loop(awaitable)
                is not _get_running_loop()):
            # A future/task bound to another loop is that loop's
            # responsibility: cancelling it from here is not
            # thread-safe if that loop runs in another thread
            # (2026-12-17 probe). Leave it untouched.
            pass
        elif _isinstance_safe(awaitable, _Task):
            if awaitable is not _current_task():
                _task_cancel(awaitable)
            _task_add_done_callback(awaitable, _consume)
        elif _isinstance_safe(awaitable, _Future):
            _future_cancel(awaitable)
            _future_add_done_callback(awaitable, _consume)
    except _BaseException:
        pass


async def bounded_await(
        awaitable, timeout: float,
        _Task=asyncio.Task, _Future=asyncio.Future,
        _CancelledError=asyncio.CancelledError,
        _current_task=asyncio.current_task,
        _get_running_loop=asyncio.get_running_loop,
        _ensure_future=asyncio.ensure_future, _wait=asyncio.wait,
        _future_get_loop=asyncio.Future.get_loop,
        _task_cancelling=cancel_requests,
        _note_outer_cancellation=note_outer_cancellation,
        _task_cancel=asyncio.Task.cancel,
        _task_result=asyncio.Task.result,
        _task_add_done_callback=asyncio.Task.add_done_callback,
        _isfinite=math.isfinite, _safe_type_name=safe_type_name,
        _max_timeout=_MAX_TIMEOUT_SECONDS,
        _dispose=_dispose, _consume=_consume,
        _isinstance_safe=_isinstance_safe,
        _type=type, _float=float, _int=int, _min=min, _str=str,
        _ValueError=ValueError, _RuntimeError=RuntimeError,
        _TimeoutError=TimeoutError, _OverflowError=OverflowError,
        _Exception=Exception, _BaseException=BaseException):
    """Await ``awaitable`` for at most ``timeout`` seconds (+ a short
    cancellation grace). Raises ``TimeoutError`` on expiry even if the
    call swallows cancellation and later returns; outer cancellation
    still propagates at once."""
    seconds = None
    if _type(timeout) in (_int, _float):
        try:
            seconds = _float(timeout)
        except _OverflowError:  # e.g. 10**400
            seconds = None
    # Snapshot the caller's cancellation count at entry: cancelling()
    # counts every request ever made, so a caller that survived an
    # earlier cancellation still reads >0 (2026-12-17 probe) and a
    # self-cancelling driver then masqueraded as fresh outer
    # cancellation. Only an increase during this call is outer.
    # Unbound base-class cancelling(): a Task-subclass caller cannot
    # forge the count or throw a secret out of the snapshot.
    current = _current_task()
    entry_cancelling = _task_cancelling(current) if (
        current is not None and _isinstance_safe(current, _Task)) else 0
    if (seconds is None or not _isfinite(seconds)
            or not 0 < seconds <= _max_timeout):
        _dispose(awaitable)
        raise _ValueError("timeout must be a finite positive number")

    if _isinstance_safe(awaitable, _Future) and _type(awaitable) not in (
            _Future, _Task):
        # Refuse the subclass; cancel the underlying work via the
        # unbound base-class method so its overrides cannot throw or
        # fake the cancellation, consume its eventual exception, and
        # attest nothing.
        _dispose(awaitable)
        raise _RuntimeError("driver call returned an untrusted future type")

    if _isinstance_safe(awaitable, _Future) and (
            _future_get_loop(awaitable)
            is not _get_running_loop()):
        # Awaiting a foreign-loop future/task surfaces asyncio's
        # repr-carrying RuntimeError (task/future reprs in caller
        # logs) and leaves the foreign task pending to be destroyed
        # (2026-12-17 probe). Refuse cleanly, touch nothing: the
        # owning loop disposes of its own future.
        raise _RuntimeError(
            "driver call returned a future from a different loop")

    async def _run():
        try:
            return await awaitable
        except _CancelledError:
            raise
        except _Exception:
            raise
        except _BaseException as exc:
            # KeyboardInterrupt/SystemExit/GeneratorExit -- and any
            # other BaseException subclass (probed 2026-12-17: a custom
            # one propagated verbatim). Never let the driver kill the
            # process, forge outer cancellation, or bypass every
            # caller's ``except Exception``; the message may carry
            # secrets. The type name is validated as an exact short
            # identifier-shaped str: a forged/raising name helper must
            # not smuggle the secret into the RuntimeError either.
            try:
                name = _safe_type_name(exc)
            except _BaseException:
                name = None
            if not (_type(name) is _str and 0 < len(name) <= 128
                    and name.replace("_", "").replace(".", "").isalnum()):
                name = "BaseException"
            raise _RuntimeError(
                f"driver call raised {name}") from None

    task = _ensure_future(_run())  # exact Task, ours
    try:
        done, _ = await _wait({task}, timeout=seconds)
        if task not in done:
            _task_cancel(task)
            # Short grace for an honest call to settle its cancellation
            # (reduces late-landing writes); a swallowing call is then
            # abandoned, and its result is discarded either way.
            done, _ = await _wait(
                {task}, timeout=_min(1.0, seconds / 10))
            if task not in done:
                _task_add_done_callback(task, _consume)
            else:
                _consume(task)  # consume, never attest
            raise _TimeoutError("driver call timed out")
    except _CancelledError:
        # wait() never raises the driver's cancellation: this is ours.
        _note_outer_cancellation()
        _task_cancel(task)
        _task_add_done_callback(task, _consume)
        raise
    try:
        return _task_result(task)
    except _CancelledError:
        # The driver cancelled itself; that is not the caller being
        # cancelled and must not masquerade as outer cancellation.
        # Only a cancellation requested during this call (count above
        # the entry snapshot) is genuinely outer.
        current = _current_task()
        if current is not None and _isinstance_safe(current, _Task) \
                and _task_cancelling(current) > entry_cancelling:
            raise
        raise _RuntimeError("driver call cancelled") from None
    except _TimeoutError:
        # The driver raised TimeoutError inside the budget; that is a
        # driver error (its message may carry secrets), not proof the
        # budget expired. Only the raise above attests a real timeout.
        raise _RuntimeError("driver call raised TimeoutError") from None
