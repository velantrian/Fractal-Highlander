"""How many cancellations a task's owner has requested, on every Python.

``asyncio.Task.cancelling()`` exists since Python 3.11. CI and the Docker
image also run 3.10, where every module that consulted it died at import
(``core.driver_bounds``) or inside its own ``except CancelledError`` arm.

On 3.11+ this module is the interpreter's own counter and nothing else.
On 3.10 the interpreter keeps no counter, so the await points that can
prove the caller itself was cancelled record it:

- ``asyncio.wait({task})`` never raises the inner task's cancellation,
  so a ``CancelledError`` out of it is the caller's own;
- a ``CancelledError`` out of ``asyncio.shield(task)`` while ``task`` is
  not cancelled is the caller's own, too.

A provider/driver that raises or cancels itself records nothing, so it
still cannot masquerade as the caller being cancelled.
"""
from __future__ import annotations

import asyncio
import weakref

if hasattr(asyncio.Task, "cancelling"):
    # Unbound base-class method: a Task subclass cannot forge the count.
    cancel_requests = asyncio.Task.cancelling

    def note_outer_cancellation() -> None:
        """The interpreter already counted it."""
else:
    _requests: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def cancel_requests(task) -> int:
        return _requests.get(task, 0)

    def note_outer_cancellation() -> None:
        """Record a cancellation proven to be aimed at the current task."""
        current = asyncio.current_task()
        if current is not None:
            _requests[current] = _requests.get(current, 0) + 1
