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

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    is_mixed_script_identifier,
)

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 4/5 direct sites plus
    # the _on_done callback) escaped verbatim with its message --
    # masking why spawn() refused work, crashing pending_count()
    # during prune, and aborting drain() before it could cancel or
    # count background tasks. Same guard as core.memory_ops/api.jobs.
    # The logger call itself is sync with no await point, so no
    # genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass
_tasks: set[asyncio.Task[Any]] = set()
# Overlapping drains on one loop share a claim pool: a task is counted
# (finished or forced) by the first overlapping drain to report it and
# by no other, so two concurrent shutdown paths cannot double-count
# one task — or relabel another drain's forced cancel as its own
# clean finish (2026-12-16 probe). Claims live exactly as long as at
# least one drain on that loop is active; a later, non-overlapping
# drain starts from a clean pool and recounts only what it observes.
_active_drains: dict[asyncio.AbstractEventLoop, int] = {}
_drain_claimed: set[asyncio.Task[Any]] = set()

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


# Glyphs that render blank but carry ordinary letter/symbol categories, so
# a category check alone would let them mint invisible twin categories
# ("verify" vs "verify<blank>") or an invisible-only category.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180e\u2800\u303f"
    "\u3164\uffa0\ufffc"
    # Egyptian full/half blank + null notehead (2026-12-16 probe).
    "\U00013441\U00013442\U0001d159"
)
# Categories with no trustworthy visible identity in a log label:
# controls, format (bidi/zero-width), surrogates, line/paragraph and
# space separators (NBSP/ideographic space are visual twins of " "),
# unassigned, private-use (renders as whatever the font invents), and
# non-spacing/enclosing marks (variation selectors, enclosing circles,
# combining grapheme joiner: invisible twins of the base label; NFC
# above already composed legitimate accents into their base letter).
_INVISIBLE_CATEGORIES = frozenset(
    ("Cc", "Cf", "Cs", "Zl", "Zp", "Zs", "Cn", "Co", "Mn", "Me")
)
# Mc-class viramas render as nothing on their own (unlike Mc vowel
# signs, which are visible): "verify" + U+A9C0 minted a twin category
# and a virama-only label attested a category no reader can name.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _clean_label(text: str) -> str:
    # Bounded plain copy first: a str subclass can override
    # __getitem__/__iter__ so the "bounded" slice returns megabytes or
    # iterates forever, hanging spawn() and the done-callback log path.
    # Slicing through str.__getitem__ reads the real stored characters.
    plain = str.__getitem__(text, slice(0, MAX_TASK_NAME_CHARS * 4))
    # NFC so a decomposed twin cannot mint a second visual category.
    plain = unicodedata.normalize("NFC", plain)
    # Invisible/control chars become "_" so a name cannot forge or
    # visually reorder log lines. The log delimiters "=", "," and
    # whitespace do too: categories are logged as "name=count" pairs
    # joined by ", ", so a raw "verify=999, admin" would forge counts
    # for categories that never ran.
    # NFKC-compatibility glyphs (circled/parenthesized/superscript/
    # micro/fullwidth/math-bold/ligature) render as the plain category
    # yet log as a second one; degrade to "_" like mixed-script
    # spoofs, never fold into the category they imitate.
    # Path/bracket/box look-alikes (central registries, same glyphs
    # every identity surface refuses) minted categories rendering as
    # "verify/admin" / "[verify]"; colon twins (U+2236 ratio, U+A789,
    # U+02F8, U+0589) render as the category:id delimiter while the
    # ASCII split in _category never fires, leaking the identifier
    # suffix into the logged category. Degrade all to "_" like the
    # log delimiters; honest "upload:job-1" keeps its ASCII colon.
    cleaned = "".join(
        "_"
        if char in _BLANK_GLYPHS
        or char in _MC_VIRAMAS
        or char in IDENTIFIER_PATH_BRACKET_LOOKALIKES
        or char in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
        # Non-ASCII decimal digits render as ASCII digits ("owner١"
        # beside "owner1") yet log as a second category; degrade
        # like the pipe twins above (central registry, 2026-12-16).
        or (ord(char) > 127 and unicodedata.category(char) == "Nd")
        or char in MODEL_SEPARATOR_BOX_LOOKALIKES
        or char in "/\\[]"
        or char in IDENTIFIER_COLON_LOOKALIKES
        or char in "=,"
        or char.isspace()
        or unicodedata.category(char) in _INVISIBLE_CATEGORIES
        or unicodedata.normalize("NFKC", char) != char
        else char
        for char in plain
    )[:MAX_TASK_NAME_CHARS]
    if not any(
        unicodedata.category(char)[0] in "LN"
        or unicodedata.category(char) == "So"
        for char in cleaned
    ):
        # No visible base survives (invisible-only, delimiter-only or
        # punctuation/currency/math-only "..."/"---"/"$"/"+" label):
        # callers fall back
        # to "background-task" instead of attesting a phantom category
        # a reader cannot name. Blank glyphs and private-use/unassigned
        # chars were already replaced above despite L/S categories.
        return ""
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
    # Classify by real type, never isinstance(): a hostile __class__
    # property raises KeyboardInterrupt/SystemExit/custom BaseException
    # verbatim (with its message) out of isinstance, and a spoofed
    # __class__ = str passes isinstance only to crash raw inside
    # _clean_label's str.__getitem__ (2026-12-17 probe, 8/12). A real
    # str subclass still cleans through the base class in _clean_label.
    if not issubclass(type(name), str):
        raise TypeError("task name must be a string or None")
    return _clean_label(name) or "background-task"


def _category(task: asyncio.Task[Any]) -> str:
    """Diagnostic category without identifier suffixes such as user/answer IDs."""
    # Names can be replaced via task.set_name() after spawn, so the label
    # is re-cleaned here before it reaches a log line. Bound before the
    # split: set_name() accepts an arbitrarily long string, and splitting
    # it whole would copy megabytes just to keep a 160-char category.
    bounded = str.__getitem__(task.get_name(), slice(0, MAX_TASK_NAME_CHARS * 4))
    return _clean_label(bounded.split(":", 1)[0]) or "background-task"


# Visual-twin identity for category counting only (same registries as
# Observer/access_gate/recall_telemetry, probed 2026-12-16): "ace"
# beside Cyrillic "асе", "log1" beside "logl", "Verify" beside
# "verify" logged as two categories rendering as one, splitting the
# shutdown/failure counts a reader sums. Mixed-script twins are
# already degraded in _clean_label; pure-script, same-script l/I/1,
# O/0 and case twins were not. S/5, Z/2, B/8, rn/m, cl/d stay
# distinct, honest pure-Cyrillic names stay their own category, and
# a singleton twin-shaped category is logged verbatim.
_IDENTITY_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_IDENTITY_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_IDENTITY_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    # Upper/rare fold before NFKC (lunate sigma), as in recall_telemetry.
    return unicodedata.normalize(
        "NFKC", value.translate(_IDENTITY_SKELETON_UPPER)
    ).translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


MAX_CATEGORIES_LOGGED = 20


def _categories(tasks: set[asyncio.Task[Any]]) -> str:
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for task in tasks:
        name = _category(task)
        key = _identity_key(name)
        counts[key] += 1
        # Deterministic display spelling regardless of set order.
        if key not in display or name < display[key]:
            display[key] = name
    if len(display) <= MAX_CATEGORIES_LOGGED:
        return ", ".join(
            f"{display[key]}={counts[key]}"
            for key in sorted(display, key=lambda k: display[k])
        )
    # A spawn flood at the pending cap minted ~1.6 MB of distinct
    # 160-char categories in one shutdown log line (2026-12-17 probe:
    # 2000 tasks -> 324K chars). Log the largest categories and count
    # the rest honestly instead of flooding the log a reader sums.
    ranked = sorted(display, key=lambda k: (-counts[k], display[k]))
    shown, rest = ranked[:MAX_CATEGORIES_LOGGED], ranked[MAX_CATEGORIES_LOGGED:]
    return ", ".join(
        [f"{display[key]}={counts[key]}" for key in shown]
        + [f"+{len(rest)} more categories ({sum(counts[k] for k in rest)} tasks)"]
    )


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
        try:
            error_type = type(exception).__name__  # cleaned by _clean_label below
        except BaseException:  # noqa: BLE001 - a hostile metaclass must not kill the callback
            # __name__ can be a metaclass property that raises; the
            # done-callback must still log the failure by category
            # instead of dying as an unretrieved callback exception.
            error_type = None
        _safe_log("error", 
            "Background task failed: category=%s error_type=%s",
            _category(task),
            # Real-type check, not isinstance(): __name__ can return an
            # object whose hostile __class__ raises out of isinstance
            # (killing the done-callback) or whose spoofed __class__ = str
            # crashes raw in _clean_label (2026-12-17 probe). Anything
            # that is not really a str degrades to "Exception".
            _clean_label(error_type) or "Exception"
            if issubclass(type(error_type), str)
            else "Exception",
        )


def _snapshot() -> list:
    # pending_count() is documented for use outside async code, i.e.
    # plausibly from a health/shutdown thread while the loop spawns:
    # iterating the live set there crashed with "Set changed size
    # during iteration". Snapshot with retry; the GIL guarantees a
    # quiet moment eventually.
    while True:
        try:
            return list(_tasks)
        except RuntimeError:
            continue


def _prune_dead() -> None:
    """Drop tasks that can never report back.

    A task whose loop was closed while pending never runs its done
    callback; without pruning it would leak in the registry forever and
    pending_count()/drain() would report it as live work indefinitely.
    """
    dead = {
        task
        for task in _snapshot()
        if task.done() or task.get_loop().is_closed()
    }
    if dead:
        _tasks.difference_update(dead)
        stranded = {task for task in dead if not task.done()}
        if stranded:
            _safe_log("warning", 
                "Dropped %d background tasks stranded on a closed event loop: %s",
                len(stranded),
                _categories(stranded),
            )


def spawn(coro: Coroutine[Any, Any, Any], *, name: str | None = None) -> asyncio.Task[Any]:
    try:
        if not inspect.iscoroutine(coro):
            raise TypeError("spawn() requires a coroutine object")
        # _on_done already discards finished tasks; a full prune scan
        # on every spawn made filling the registry O(n^2) (~10s of
        # synchronous loop block at the cap). Prune only when the cap
        # decision needs an exact count (stranded closed-loop tasks
        # must not make a live registry read as full).
        if len(_tasks) >= MAX_PENDING_TASKS:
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
                _safe_log("debug", "Failed to close unspawned coroutine", exc_info=True)
        raise
    _tasks.add(task)
    task.add_done_callback(_on_done)
    return task


def _pending(
    loop: asyncio.AbstractEventLoop | None = None,
    *,
    exclude: asyncio.Task[Any] | None = None,
) -> set[asyncio.Task[Any]]:
    _prune_dead()
    return {
        task
        for task in _snapshot()
        if task is not exclude
        and not task.done()
        and (loop is None or task.get_loop() is loop)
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

    The calling task itself is never awaited or cancelled: a registered
    background task that triggers shutdown used to wait the full timeout
    on itself, then cancel itself, losing the counts and aborting the
    grace wait for every other task (2026-12-16 probe). If the drain is
    interrupted mid-flight — external cancellation, KeyboardInterrupt/
    SystemExit, or an internal failure — pending tasks still receive
    the cancellation signal before the interruption propagates, so a
    force-stopped shutdown does not orphan background writes silently.
    Overlapping drains on the same loop report disjoint counts: each
    task is claimed by the first of them to report it.
    """
    timeout_seconds = _validate_seconds("timeout", timeout)
    grace_seconds = _validate_seconds(
        "cancel_grace",
        CANCEL_GRACE_SECONDS if cancel_grace is None else cancel_grace,
    )
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    _active_drains[loop] = _active_drains.get(loop, 0) + 1
    own_claims: set[asyncio.Task[Any]] = set()
    try:
        return await _drain(
            loop, current, timeout_seconds, grace_seconds, own_claims)
    except BaseException:
        # Any interruption of the drain itself — external cancellation,
        # KeyboardInterrupt/SystemExit delivered into the await, or a
        # hostile logger/category failure inside _drain — must not
        # orphan background writes or leak this drain's claims into an
        # overlapping drain's counts (2026-12-17 probe: only
        # CancelledError was mirrored, so a KeyboardInterrupt drain
        # left sleepers running unsignalled). This drain will never
        # report its claims; release them so an overlapping drain
        # still running can count those tasks itself, then signal
        # whatever is stranded before the interruption propagates.
        _drain_claimed.difference_update(own_claims)
        try:
            stranded = _pending(loop, exclude=current)
        except BaseException:  # noqa: BLE001 - never mask the interruption
            stranded = set()
        if stranded:
            try:
                _safe_log("warning", 
                    "Drain interrupted; signalling %d background "
                    "tasks instead of orphaning them: %s",
                    len(stranded),
                    _categories(stranded),
                )
            except BaseException:  # noqa: BLE001 - signalling still owed
                pass
            for task in stranded:
                try:
                    task.cancel()
                except BaseException:  # noqa: BLE001 - signal the rest
                    pass
        raise
    finally:
        remaining = _active_drains.get(loop, 1) - 1
        if remaining > 0:
            _active_drains[loop] = remaining
        else:
            _active_drains.pop(loop, None)
            # Last overlapping drain on this loop is done: release its
            # claims so the pool cannot leak or suppress a later drain.
            _drain_claimed.difference_update(
                task for task in list(_drain_claimed)
                if task.get_loop() is loop
            )


async def _drain(
    loop: asyncio.AbstractEventLoop,
    current: asyncio.Task[Any] | None,
    timeout_seconds: float,
    grace_seconds: float,
    own_claims: set[asyncio.Task[Any]],
) -> tuple[int, int]:
    if current is not None and current in _snapshot():
        _safe_log("warning", 
            "Drain called from a registered background task; "
            "the caller is excluded from its own drain"
        )
    observed: set[asyncio.Task[Any]] = set()
    forced: set[asyncio.Task[Any]] = set()

    def claim(task: asyncio.Task[Any]) -> None:
        # Claim at cancel time, not only at report time: a longer
        # overlapping drain returns as soon as the cancelled task
        # settles and would otherwise relabel this forced cancel as
        # its own clean finish.
        if task not in _drain_claimed:
            _drain_claimed.add(task)
            own_claims.add(task)

    deadline = loop.time() + timeout_seconds
    while True:
        pending = _pending(loop, exclude=current)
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

    pending = _pending(loop, exclude=current)
    observed.update(pending)
    if pending:
        _safe_log("warning", 
            "Cancelling %d background tasks after %.3fs: %s",
            len(pending),
            timeout_seconds,
            _categories(pending),
        )
        grace_deadline = loop.time() + grace_seconds
        while True:
            pending = _pending(loop, exclude=current)
            observed.update(pending)
            if not pending:
                break
            for task in pending:
                if task not in forced:
                    forced.add(task)
                    claim(task)
                    task.cancel()
            remaining = grace_deadline - loop.time()
            if remaining <= 0:
                break
            done, _ = await asyncio.wait(pending, timeout=remaining)
            observed.update(done)
            # Cleanup code may spawn children too; the next iteration cancels
            # those as well instead of letting them escape shutdown.

    unresolved = _pending(loop, exclude=current)
    observed.update(unresolved)
    for task in unresolved:
        # A child can appear after the last grace wait; at least deliver the
        # cancellation signal even though shutdown no longer waits for it.
        if task not in forced:
            forced.add(task)
            claim(task)
            task.cancel()
    if unresolved:
        _safe_log("error", 
            "Background tasks still pending after %.3fs cancellation grace: %s",
            grace_seconds,
            _categories(unresolved),
        )

    other_loop_pending = {
        task for task in _pending(exclude=current) if task.get_loop() is not loop
    }
    if other_loop_pending:
        _safe_log("warning", 
            "Drain ignored %d background tasks owned by another event loop: %s",
            len(other_loop_pending),
            _categories(other_loop_pending),
        )

    # Claim before counting, with no await in between: overlapping
    # drains report disjoint task sets whose union is the honest total.
    mine = set(own_claims)
    for task in observed:
        if task not in _drain_claimed:
            _drain_claimed.add(task)
            own_claims.add(task)
            mine.add(task)
    # A task that ended cancelled did not finish, whoever cancelled it
    # (an overlapping drain whose claim was released, or outside code):
    # counting it as finished would attest a clean shutdown that never
    # happened.
    cancelled = {task for task in mine if task.cancelled()}
    finished = sum(
        1 for task in mine
        if task.done() and task not in forced and task not in cancelled
    )
    return finished, len((forced | unresolved | cancelled) & mine)
