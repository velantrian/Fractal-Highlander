"""
Upload Job Management Module

Handles background job tracking for file uploads.
Extracted from api.py to fix circular imports.

Hardened 2026-12-15: callers never receive a live reference (a leaked
dict let any holder forge stage="done"), updates are whitelist- and
type-validated atomically, and dirty ids/counters/timestamps fail
closed instead of crashing or silently corrupting job state.
Subclass forgery is refused at the boundary: only exact plain types
(str/int/float/list/tuple/dict/datetime) are stored, every collection
and number is capped before it is scanned or copied, owner ids are
NFKC-canonicalised so visual twins cannot mint a parallel partition,
and the finish verdict is read only from an exact dict via base-class
access (a dict subclass get() once forged done/complete from failed).
"""

import functools
import logging
import math
import threading
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo as _ZoneInfo

from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    IDENTITY_RARE_GLYPH_SKELETON,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    MC_VIRAMA_GLYPHS,
)
from core.types import UploadJobStatus, TimingProfile, JobTiming, JobStage  # noqa: F401

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 7/8 sites) escaped
    # verbatim with its message after the job was already created,
    # updated, deleted, cleaned up or evicted, so the caller lost the
    # id/verdict of a state change that had in fact happened. Same
    # guard as core.memory_ops/core.llm. The logger call itself is
    # sync with no await point, so no genuine cancellation is
    # swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass

_upload_jobs: Dict[str, UploadJobStatus] = {}

_STAGES = {"pending", "ingest", "rate_limited", "error", "done",
           "done_with_warnings"}
_COMPLETENESS = {"complete", "partial", "failed", "unconfirmed", "unknown"}
_TIMING_KEYS = {"job_created_at", "upload_request_started_at",
                "ingest_started_at", "ingest_finished_at", "per_chunk"}
_COUNTER_KEYS = ("chunks", "added", "skipped_existing", "skipped_claim_held",
                 "unconfirmed_existing", "unconfirmed_writes",
                 "failed_chunks", "degraded_chunks")
_MAX_TEXT = 2000
_MAX_WARNINGS = 100
_MAX_WARNINGS_IN = 10000
_MAX_COUNTER = 10 ** 12
_MAX_PROFILE_KEYS = 64
_MAX_PER_CHUNK = 10000
_MAX_RETRY_SECONDS = 30 * 86400
MAX_JOBS = 1000
_lock = threading.RLock()
_TERMINAL = {"done", "done_with_warnings", "error"}
# Glyphs that render blank but are not category C/Zs: braille blank,
# Hangul fillers, object replacement, Egyptian full/half blank
# (U+13441/U+13442, Lo) and musical null notehead (U+1D159, So).
# A suffix of one minted an invisible owner twin with its own job
# partition; a blank alone attested an owner/job id nobody can read.
_BLANK_GLYPHS = frozenset("\u2800\u303f\u3164\ufffc\u115f\u1160\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so the Cc/Cf
# refusal missed them; twins were refused only incidentally by the
# mixed-script check, which is a heuristic, not this guarantee.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing after a base letter, so
# "velan"+U+A9C0 minted an invisible twin owner partition (and twin
# profile/per-chunk keys) past the blank/category checks. The other
# visible Mc vowel signs (Devanagari etc.) stay legitimate.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# Visual-twin skeleton (same registries as Observer/access_gate/
# config): owner "l1" beside "I1", "O0"/"00" or all-Cyrillic "асе"
# beside Latin "ace" minted parallel job partitions nobody can tell
# apart in logs/UI, and profile/per_chunk keys {"l1":..,"I1":..}
# rendered two identical rows (probed 2026-12-16). Matching stays
# exact (a twin requester is denied, never folded in); only minting
# a second twin partition / twin keys in one dict is refused.
# S/5, Z/2, B/8 and multi-glyph rn/m, cl/d stay distinct; a single
# twin-shaped owner/key alone stays valid.
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    return value.translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _has_skeleton_twin_keys(keys) -> bool:
    seen = {}
    for key in keys:
        folded = _identity_key(key)
        if folded in seen and seen[folded] != key:
            return True
        seen[folded] = key
    return False

# Whole central twin registries, as the closed modules apply them:
# _clean_owner once accepted every separator/dot/colon/pipe/backslash/
# path-bracket/box/non-ASCII-digit twin, minting a parallel owner
# partition, and profile/per_chunk keys had the same hole. Honest
# ASCII delimiters (- _ . : | ') stay legal.
_LABEL_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | _MC_VIRAMAS
)


def _has_twin(text) -> bool:
    # Edge dot twins too: the central predicate's Catalan exception
    # waves "shell\u00b7" through (empty neighbour), yet it renders
    # as the forbidden "shell" with a dot.
    return (any(ch in _LABEL_TWINS for ch in text)
            or (text and (text[0] in IDENTIFIER_DOT_LOOKALIKES
                          or text[-1] in IDENTIFIER_DOT_LOOKALIKES))
            or has_identifier_dot_lookalike(text)
            or has_non_ascii_decimal_digit(text))


def _is_variation_selector(ch) -> bool:
    return 0xFE00 <= ord(ch) <= 0xFE0F or 0xE0100 <= ord(ch) <= 0xE01EF


def _dirty_label(text) -> bool:
    if _has_twin(text):
        return True
    prev = ""
    for ch in text:
        if (ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
                or unicodedata.category(ch).startswith("C")
                or unicodedata.category(ch) == "Me"
                # A variation selector after a letter/number is an
                # invisible twin suffix; after an emoji (So) it is
                # honest presentation ("☀️") and stays.
                or (_is_variation_selector(ch) and prev
                    and unicodedata.category(prev)[0] in "LN")):
            return True
        prev = ch
    return False


def _has_visible_base(text) -> bool:
    # L/N/So only: "$"/"+" (other S) attested a phantom owner/key.
    return any(ch not in _BLANK_GLYPHS
               and (unicodedata.category(ch)[0] in "LN"
                    or unicodedata.category(ch) == "So")
               for ch in text)


_ASCII_CONTROL_DELETE = {i: None for i in range(32)} | {127: None}


def _strip_invisible(text) -> str:
    """Drop glyphs no reader sees from prose instead of storing them.

    ZWJ/ZWNJ stay (emoji sequences, Indic shaping); a variation
    selector stays only after an So emoji.
    """
    if text.isascii():
        # Every invisible class above is non-ASCII except Cc, so the
        # ASCII case is exactly "delete controls" at C speed; the
        # per-char loop cost ~0.15 s per 100 capped warnings.
        return text.translate(_ASCII_CONTROL_DELETE)
    # Already-clean text (the common re-validation of a stored
    # warning, whose "…" truncation marker defeats the ASCII path):
    # decide per unique glyph at C speed instead of per character.
    # Variation selectors are context-dependent, so their presence
    # still takes the exact loop below.
    if all(not _is_variation_selector(ch)
           and ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
           and ch not in _FORMAT_MN
           and not unicodedata.category(ch).startswith("C")
           and unicodedata.category(ch) != "Me"
           for ch in set(text)):
        return text
    out = []
    prev = ""
    for ch in text:
        if (ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
                or unicodedata.category(ch) == "Me"
                or (unicodedata.category(ch).startswith("C")
                    and ch not in ("\u200c", "\u200d"))
                or (_is_variation_selector(ch)
                    and not (prev
                             and unicodedata.category(prev) == "So"))):
            continue
        out.append(ch)
        prev = ch
    return "".join(out)


def _clean_prose(value, cap):
    """Plain, invisible-stripped prose, else None.

    Non-empty prose must carry a visible L/N/So base: "..."/"---"/"$"
    once attested a phantom error/warning no reader could inspect.
    Empty stays empty (callers distinguish absent from blank).
    """
    plain = _plain_str(value, cap)
    if plain is None:
        return None
    cleaned = _strip_invisible(plain)
    if plain and not cleaned:
        # Invisible-only input is a phantom, not an honest clearing
        # (raw "" above stays a clearing).
        return None
    if cleaned and not _has_visible_base(cleaned):
        return None
    if str.__len__(value) > cap:
        # Truncation is marked, never silent: a 5000-char error once
        # attested as a complete 2000-char one. Marker fits the cap.
        marker = "…[truncated]"
        cleaned = cleaned[:cap - len(marker)] + marker
    return cleaned


def _has_visible_text(text) -> bool:
    return _has_visible_base(_strip_invisible(text))



def _locked(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _lock:
            return fn(*args, **kwargs)
    return wrapper


def _plain_str(value, cap):
    """Exact str rebuilt plain and truncated, else None."""
    if type(value) is not str:
        return None
    return str.__getitem__(value, slice(0, cap))


def _plain_datetime(value):
    """Exact datetime rebuilt from base-class fields, else None.

    The tzinfo carrier is not passed through raw: a hostile tzinfo
    stored verbatim raised KeyboardInterrupt(secret) later at
    isoformat/str/arithmetic on the read-back job (2026-12-17 probe).
    Exact timezone/ZoneInfo keep their semantics; any other tzinfo
    is frozen at the offset validated here (mirror
    core.custom_entities._aware), and a raising/out-of-range offset
    refuses the stamp instead of storing a time bomb.
    """
    if type(value) is not datetime:
        return None
    fields = (
        datetime.year.__get__(value), datetime.month.__get__(value),
        datetime.day.__get__(value), datetime.hour.__get__(value),
        datetime.minute.__get__(value), datetime.second.__get__(value),
        datetime.microsecond.__get__(value))
    fold = datetime.fold.__get__(value)
    tz = datetime.tzinfo.__get__(value)
    if tz is None or type(tz) is timezone or type(tz) is _ZoneInfo:
        return datetime(*fields, tzinfo=tz, fold=fold)
    plain = datetime(*fields, tzinfo=tz, fold=fold)
    try:
        offset = tz.utcoffset(plain)
    except BaseException:  # noqa: BLE001 - sync, no await point
        return None
    if offset is None:
        return datetime(*fields, fold=fold)
    if not issubclass(type(offset), timedelta):
        return None
    fixed = timedelta(
        days=timedelta.days.__get__(offset),
        seconds=timedelta.seconds.__get__(offset),
        microseconds=timedelta.microseconds.__get__(offset))
    if not (timedelta(hours=-24) < fixed < timedelta(hours=24)):
        return None
    return datetime(*fields, tzinfo=timezone(fixed), fold=fold)


def _evict_for_capacity(owner) -> bool:
    """Make room without deleting another owner's live job.

    The creating owner's own terminal verdict goes first, then a
    foreign terminal verdict (oldest first, logged — a foreign
    verdict once vanished silently), then only the creating owner's
    own oldest job may be sacrificed. When every slot holds a
    foreign pending/ingest job, creation refuses honestly (empty
    id) instead of a cross-owner eviction DoS that silently deleted
    the oldest foreign pending job.
    """
    while len(_upload_jobs) >= MAX_JOBS:
        victim = next((j for j, v in _upload_jobs.items()
                       if type(v) is dict
                       and dict.get(v, "stage") in _TERMINAL
                       and dict.get(v, "owner_id") == owner), None)
        foreign_terminal = False
        if victim is None:
            victim = next((j for j, v in _upload_jobs.items()
                           if type(v) is dict
                           and dict.get(v, "stage") in _TERMINAL), None)
            foreign_terminal = victim is not None
        if victim is None:
            victim = next((j for j, v in _upload_jobs.items()
                           if type(v) is dict
                           and dict.get(v, "owner_id") == owner), None)
        if victim is None:
            return False
        if foreign_terminal:
            _safe_log("warning", 
                "Evicting foreign terminal job %s (stage=%s) for "
                "capacity; its verdict is no longer readable",
                victim, dict.get(_upload_jobs[victim], "stage"))
        del _upload_jobs[victim]
    return True


def _valid_id(job_id) -> bool:
    return (type(job_id) is str and 0 < str.__len__(job_id) <= 512
            and job_id == str.strip(job_id)
            and not _dirty_label(job_id) and _has_visible_base(job_id))


def _clean_owner(owner_id):
    """Canonical owner id, None when absent, False when dirty."""
    if owner_id is None:
        return None
    if type(owner_id) is not str or str.__len__(owner_id) > 1024:
        return False
    cleaned = unicodedata.normalize("NFKC", owner_id)
    if (not cleaned or len(cleaned) > 200 or cleaned != str.strip(cleaned)
            or not _has_visible_base(cleaned)
            or any(ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
                   or unicodedata.category(ch).startswith("C")
                   or unicodedata.category(ch) == "Me"
                   or unicodedata.category(ch) in ("Zl", "Zp")
                   or ch.isspace()
                   or 0xFE00 <= ord(ch) <= 0xFE0F
                   or 0xE0100 <= ord(ch) <= 0xE01EF
                   for ch in cleaned)
            or _has_twin(cleaned)
            or is_mixed_script_identifier(cleaned)):
        return False
    return cleaned


def _owner_allowed(job, owner_id) -> bool:
    if type(job) is not dict:
        return False
    stored = dict.get(job, "owner_id")
    if owner_id is None:
        return stored is None
    cleaned = _clean_owner(owner_id)
    return cleaned is not False and type(stored) is str and stored == cleaned


def _nonneg_int(value) -> bool:
    return type(value) is int and 0 <= value <= _MAX_COUNTER


def _finite_nonneg(value, cap=_MAX_COUNTER) -> bool:
    if type(value) is int:
        return 0 <= value <= cap
    return type(value) is float and math.isfinite(value) and 0 <= value <= cap


def _clean_warnings(value, *, strict=True):
    if type(value) not in (list, tuple):
        return None
    if len(value) > _MAX_WARNINGS_IN:
        return None
    out = []
    total = 0
    for w in value:
        if type(w) is not str and strict:
            # Non-text warnings were silently dropped on the update
            # path, attesting a clean list over unreadable entries
            # (finish_* keeps them visible via warnings_unreadable
            # and passes strict=False so readable ones survive).
            return None
        if type(w) is str:
            cleaned = _clean_prose(w, _MAX_TEXT)
            if not cleaned:
                # Phantom/invisible-only warning: unreadable, not a
                # warning a reader can inspect. finish_* flags the
                # doubt; update_* rejects the field outright.
                return None
            total += 1
            if len(out) < _MAX_WARNINGS:
                out.append(cleaned)
    if total > _MAX_WARNINGS:
        # Truncation is marked, never silent: 150 warnings once
        # attested as a complete list of 100.
        out = out[:_MAX_WARNINGS - 1] + [
            f"warnings_truncated: {total - (_MAX_WARNINGS - 1)} "
            "more warnings not stored"]
    return out


def _clean_timing(value):
    if type(value) is not dict or len(value) > len(_TIMING_KEYS):
        return None
    cleaned = {}
    for key, item in dict.items(value):
        if type(key) is not str or key not in _TIMING_KEYS:
            return None
        if key == "per_chunk":
            if type(item) not in (list, tuple) or len(item) > _MAX_PER_CHUNK:
                return None
            rows = []
            for row in item:
                if type(row) is not dict or len(row) > 32:
                    return None
                clean_row = {}
                for rk, rv in dict.items(row):
                    if (type(rk) is not str or not (0 < len(rk) <= 64)
                            or _dirty_label(rk) or not _has_visible_base(rk)):
                        return None
                    if rv is None or type(rv) is bool:
                        clean_row[rk] = rv
                    elif type(rv) is str:
                        cleaned_rv = _clean_prose(rv, _MAX_TEXT)
                        if cleaned_rv is None:
                            return None
                        clean_row[rk] = cleaned_rv
                    elif _finite_nonneg(rv) or (type(rv) in (int, float)
                                                 and _finite_nonneg(-rv)):
                        clean_row[rk] = rv
                    else:
                        return None
                if _has_skeleton_twin_keys(clean_row):
                    return None
                rows.append(clean_row)
            cleaned[key] = rows
        elif item is None:
            cleaned[key] = None
        else:
            plain = _plain_datetime(item)
            if plain is None:
                return None
            cleaned[key] = plain
    return cleaned


def _validate_fields(fields: dict):
    cleaned = {}
    for key, value in fields.items():
        if type(key) is not str:
            return None
        if key == "stage":
            if type(value) is not str or value not in _STAGES:
                return None
        elif key == "completeness":
            if type(value) is not str or value not in _COMPLETENESS:
                return None
        elif key in ("total_chunks", "processed_chunks", "attempt"):
            if value is not None and not _nonneg_int(value):
                return None
        elif key in ("error", "message"):
            if value is not None:
                value = _clean_prose(value, _MAX_TEXT)
                if value is None:
                    return None
        elif key == "warnings":
            value = _clean_warnings(value)
            if value is None:
                return None
        elif key == "retry_in_seconds":
            if not _finite_nonneg(value, _MAX_RETRY_SECONDS):
                return None
        elif key == "profile":
            if type(value) is not dict or len(value) > _MAX_PROFILE_KEYS:
                return None
            profile = {}
            for pk, pv in dict.items(value):
                if (type(pk) is not str or not (0 < len(pk) <= 64)
                        or _dirty_label(pk) or not _has_visible_base(pk)
                        or not _finite_nonneg(pv)):
                    return None
                profile[pk] = pv
            if _has_skeleton_twin_keys(profile):
                return None
            value = profile
        elif key == "counters":
            if type(value) is not dict or len(value) > len(_COUNTER_KEYS):
                return None
            counters = {}
            for ck, cv in dict.items(value):
                if type(ck) is not str or ck not in _COUNTER_KEYS or not _nonneg_int(cv):
                    return None
                counters[ck] = cv
            value = counters
        elif key == "timing":
            value = _clean_timing(value)
            if value is None:
                return None
        else:
            return None
        cleaned[key] = value
    return cleaned


def _safe_copy(value, depth=0, _memo=None):
    """Bounded plain copy; poisoned legacy values cannot crash a read.

    Shared substructures are copied once (memo by id): a legacy DAG
    [leaf]*50 nested 4 deep expanded to millions of nodes and froze
    a read for 8.3 s under the job lock (2026-12-17 probe), although
    the stored object itself is tiny. Aliases in the returned copy
    share the copy, never the stored original.
    """
    if value is None or type(value) is bool:
        return value
    if type(value) is str:
        return str.__getitem__(value, slice(0, 100000))
    if type(value) is int:
        return value if abs(value) <= _MAX_COUNTER else None
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) is datetime:
        return _plain_datetime(value)
    if depth >= 8:
        return None
    if type(value) is dict:
        if _memo is None:
            _memo = {}
        hit = _memo.get(id(value))
        if hit is not None:
            return hit
        out = {}
        _memo[id(value)] = out
        for k, v in list(dict.items(value))[:10000]:
            if type(k) is str:
                out[str.__getitem__(k, slice(0, 512))] = _safe_copy(
                    v, depth + 1, _memo)
        return out
    if type(value) in (list, tuple):
        if _memo is None:
            _memo = {}
        hit = _memo.get(id(value))
        if hit is not None:
            return hit
        out = []
        _memo[id(value)] = out
        out.extend(_safe_copy(v, depth + 1, _memo)
                   for v in list(value)[:10000])
        return out
    return None


@_locked
def create_upload_job(owner_id=None) -> str:
    owner = _clean_owner(owner_id)
    if owner is False:
        return ""
    if owner is not None and any(
            type(v) is dict
            and type(dict.get(v, "owner_id")) is str
            and dict.get(v, "owner_id") != owner
            and _identity_key(dict.get(v, "owner_id"))
            == _identity_key(owner)
            for v in _upload_jobs.values()):
        _safe_log("warning", "Refused skeleton-twin owner partition")
        return ""
    if not _evict_for_capacity(owner):
        return ""
    job_id = str(uuid4())
    now = datetime.now(timezone.utc)
    _upload_jobs[job_id] = {
        "owner_id": owner,
        "owner_status": "present" if owner is not None else "OWNER_MISSING",
        "stage": JobStage.PENDING.value,
        "total_chunks": None,
        "processed_chunks": 0,
        "started_at": now.isoformat(),
        "error": None,
        "warnings": [],
        "profile": {"chunking_time": 0, "embedding_calls": 0,
                    "embedding_time": 0, "graph_time": 0, "total_time": 0},
        "timing": {"job_created_at": now, "upload_request_started_at": None,
                   "ingest_started_at": None, "ingest_finished_at": None,
                   "per_chunk": []},
    }
    _safe_log("debug", "Created upload job %s", job_id)
    return job_id


def _apply_update(job_id, owner_id, fields, *, verdict: bool) -> bool:
    if (not _valid_id(job_id) or job_id not in _upload_jobs
            or not _owner_allowed(_upload_jobs.get(job_id), owner_id)):
        _safe_log("warning", "Attempted to update non-existent job")
        return False
    job = _upload_jobs[job_id]
    if type(job) is dict and dict.get(job, "stage") in _TERMINAL:
        # A published verdict is final: a later finish/update once
        # flipped done -> error -> pending, erasing the outcome.
        return False
    cleaned = _validate_fields(fields)
    if cleaned is None:
        _safe_log("warning", "Rejected invalid job update fields: %s",
                       sorted(str(k)[:40] for k in fields))
        return False
    if not verdict:
        # Success verdicts are finish_upload_job's alone: a direct
        # update once attested done/complete over failed_chunks=99,
        # bypassing the finish contradiction check entirely.
        # Counters likewise only arrive with that verdict. The one
        # terminal update left is the honest failure path app.py
        # uses on exceptions (stage="error", completeness unknown/
        # failed); it attests no success.
        stage = cleaned.get("stage")
        completeness = cleaned.get("completeness")
        stored = dict.get(job, "completeness") if type(job) is dict else None
        if ("counters" in cleaned
                or stage in ("done", "done_with_warnings")
                or completeness in ("complete", "partial", "unconfirmed")
                or (completeness in ("failed", "unknown")
                    and stage != "error")
                or stored in ("complete", "partial", "unconfirmed")):
            return False
    total = cleaned.get("total_chunks", dict.get(job, "total_chunks")
                        if type(job) is dict else None)
    processed = cleaned.get("processed_chunks",
                            dict.get(job, "processed_chunks")
                            if type(job) is dict else None)
    if (_nonneg_int(total) and _nonneg_int(processed)
            and processed > total):
        return False
    if not verdict and type(job) is dict:
        # Progress is monotonic within an attempt: ingest 9/10
        # attempt3 once regressed to pending 0/10 attempt1, erasing
        # the recorded progress. Stage/progress may go backwards
        # only honestly — with a strictly growing attempt (retry);
        # attempt itself never decreases or clears.
        stored_attempt = dict.get(job, "attempt")
        new_attempt = cleaned.get("attempt", stored_attempt)
        if _nonneg_int(stored_attempt):
            if not _nonneg_int(new_attempt) \
                    or new_attempt < stored_attempt:
                return False
        retry = (_nonneg_int(stored_attempt)
                 and _nonneg_int(new_attempt)
                 and new_attempt > stored_attempt)
        if not retry:
            stage_rank = {"pending": 0, "ingest": 1, "rate_limited": 1,
                          "error": 2, "done": 2, "done_with_warnings": 2}
            stored_stage = dict.get(job, "stage")
            new_stage = cleaned.get("stage", stored_stage)
            if stored_stage in stage_rank and new_stage in stage_rank \
                    and stage_rank[new_stage] < stage_rank[stored_stage]:
                return False
            for key in ("processed_chunks", "total_chunks"):
                stored_value = dict.get(job, key)
                if _nonneg_int(stored_value):
                    new_value = cleaned.get(key, stored_value)
                    if not _nonneg_int(new_value) \
                            or new_value < stored_value:
                        return False
    _upload_jobs[job_id].update(cleaned)
    _safe_log("debug", "Updated job %s: %s", job_id, list(cleaned))
    return True


@_locked
def update_upload_job(job_id: str, owner_id=None, **fields) -> bool:
    return _apply_update(job_id, owner_id, fields, verdict=False)


@_locked
def set_job_timing(job_id: str, key: str, value, owner_id=None) -> bool:
    if (not _valid_id(job_id) or job_id not in _upload_jobs
            or not _owner_allowed(_upload_jobs.get(job_id), owner_id)):
        return False
    if type(key) is not str or key not in _TIMING_KEYS or key == "per_chunk":
        return False
    plain = None if value is None else _plain_datetime(value)
    if value is not None and plain is None:
        return False
    if dict.get(_upload_jobs[job_id], "stage") in _TERMINAL:
        return False
    timing = dict.get(_upload_jobs[job_id], "timing")
    if type(timing) is not dict:
        return False
    timing[key] = plain
    return True


@_locked
def finish_upload_job(job_id: str, result: dict, owner_id=None, **fields) -> bool:
    if type(result) is not dict or len(result) > 1000:
        return False
    completeness = dict.get(result, "completeness")
    if type(completeness) is not str or completeness not in _COMPLETENESS - {"unknown"}:
        completeness = "unknown"
    raw_warnings = dict.get(result, "warnings", [])
    warnings = _clean_warnings(raw_warnings, strict=False)
    # Unreadable/oversized/non-text warnings were dropped to [] and a
    # clean "done" was attested over them; keep the doubt visible.
    # No text rescan here: when _clean_warnings returned a list, every
    # str warning already proved visible inside its truncated form
    # (a phantom returns None above), so only non-text entries can
    # still be unreadable. Rescanning full text cost 9.3 s for
    # 100x200k warnings (2026-12-17 probe) under the job lock.
    warnings_unreadable = warnings is None or (
        type(raw_warnings) in (list, tuple)
        and any(type(w) is not str
                for w in raw_warnings[:_MAX_WARNINGS_IN]))
    if warnings is None:
        warnings = []
    if warnings_unreadable and completeness != "failed":
        warnings = warnings[:_MAX_WARNINGS - 1] + ["warnings_unreadable"]
    status = dict.get(result, "status")
    counters = {key: dict.get(result, key) for key in _COUNTER_KEYS
                if dict.__contains__(result, key)
                and _nonneg_int(dict.get(result, key))}
    counters_unreadable = any(
        dict.__contains__(result, key)
        and not _nonneg_int(dict.get(result, key))
        for key in _COUNTER_KEYS)
    bad = sum(counters.get(key, 0) for key in
              ("failed_chunks", "degraded_chunks", "skipped_claim_held",
               "unconfirmed_existing", "unconfirmed_writes"))
    if type(status) is str and status == "error" \
            and completeness == "complete":
        completeness = "failed"
    chunks_value = dict.get(result, "chunks")
    # "complete" must account for every chunk: chunks present and
    # positive, added/skipped_existing actually reported (a missing
    # counter is not a zero), and their sum exactly the chunk total.
    # Under-accounting (chunks=10, added=0, skipped=0), overcounting
    # and complete-without-chunks (added=100, no total) all attested
    # done/complete before this check.
    accounted = (_nonneg_int(chunks_value) and chunks_value > 0
                 and "added" in counters and "skipped_existing" in counters
                 and counters["added"] + counters["skipped_existing"]
                 == chunks_value)
    if completeness == "complete" and (bad or counters_unreadable
                                       or not accounted):
        # "complete" beside failed/degraded/unconfirmed counters (or
        # counters that could not be read / do not add up) is a
        # contradiction, not a clean verdict.
        completeness = "partial"
        if "counters_contradict_complete" not in warnings:
            warnings = warnings[:_MAX_WARNINGS - 1] + [
                "counters_contradict_complete"]
    stage = ("error" if completeness == "failed"
             or (type(status) is str and status == "error")
             else "done" if completeness == "complete" and not warnings
             else "done_with_warnings")
    fields.pop("stage", None)
    fields.pop("completeness", None)
    fields.pop("counters", None)
    fields.pop("warnings", None)
    chunks = dict.get(result, "chunks")
    if _nonneg_int(chunks):
        fields.update(total_chunks=chunks, processed_chunks=chunks)
    return _apply_update(job_id, owner_id,
                         {"stage": stage, "completeness": completeness,
                          "counters": counters, "warnings": warnings,
                          **fields},
                         verdict=True)


@_locked
def get_upload_job(job_id: str, owner_id=None) -> Optional[UploadJobStatus]:
    if not _valid_id(job_id):
        return None
    job = _upload_jobs.get(job_id)
    if job is None or not _owner_allowed(job, owner_id):
        return None
    return _safe_copy(job)


@_locked
def delete_upload_job(job_id: str, owner_id=None) -> bool:
    if (_valid_id(job_id) and job_id in _upload_jobs
            and _owner_allowed(_upload_jobs.get(job_id), owner_id)):
        del _upload_jobs[job_id]
        _safe_log("debug", "Deleted job %s", job_id)
        return True
    return False


@_locked
def cleanup_old_jobs(max_age_hours: int = 24) -> int:
    if not _finite_nonneg(max_age_hours, 24 * 3650) or max_age_hours == 0:
        return 0
    now = datetime.now(timezone.utc)
    to_remove = []
    for job_id, job in list(_upload_jobs.items()):
        started_at = dict.get(job, "started_at") if type(job) is dict else None
        if type(started_at) is not str or len(started_at) > 128:
            continue
        # Central contract, not bare fromisoformat: twin spellings
        # ("+00:60" carried an hour, arbitrary separator, week
        # without weekday, "-00:00" unknown offset) attested a start
        # moment and deleted the job while normalize_dt refused the
        # same string (2026-12-17 probe). Naive still means UTC;
        # an unprovable stamp keeps the job, as garbage did.
        from core.datetime_utils import normalize_dt

        job_time = normalize_dt(started_at)
        if job_time is None:
            continue
        if (now - job_time).total_seconds() / 3600 > max_age_hours:
            to_remove.append(job_id)
    for job_id in to_remove:
        del _upload_jobs[job_id]
    if to_remove:
        _safe_log("info", "Cleaned up %d old jobs", len(to_remove))
    return len(to_remove)


@_locked
def get_all_jobs(owner_id=None) -> Dict[str, UploadJobStatus]:
    if owner_id is None:
        return {jid: _safe_copy(job) for jid, job in _upload_jobs.items()
                if type(job) is dict and dict.get(job, "owner_id") is None}
    return {jid: _safe_copy(job) for jid, job in _upload_jobs.items()
            if _owner_allowed(job, owner_id)
            and dict.get(job, "owner_id") is not None}


@_locked
def get_job_count() -> int:
    return len(_upload_jobs)
