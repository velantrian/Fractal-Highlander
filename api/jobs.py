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
from datetime import datetime, timezone
from typing import Dict, Optional
from uuid import uuid4

from core.text_utils import is_mixed_script_identifier
from core.types import UploadJobStatus, TimingProfile, JobTiming, JobStage  # noqa: F401

logger = logging.getLogger(__name__)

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
    """Exact datetime rebuilt from base-class fields, else None."""
    if type(value) is not datetime:
        return None
    return datetime(
        datetime.year.__get__(value), datetime.month.__get__(value),
        datetime.day.__get__(value), datetime.hour.__get__(value),
        datetime.minute.__get__(value), datetime.second.__get__(value),
        datetime.microsecond.__get__(value),
        tzinfo=datetime.tzinfo.__get__(value),
        fold=datetime.fold.__get__(value))


def _evict_for_capacity():
    while len(_upload_jobs) >= MAX_JOBS:
        victim = next((j for j, v in _upload_jobs.items()
                       if type(v) is dict and dict.get(v, "stage") in _TERMINAL), None)
        if victim is None:
            victim = next(iter(_upload_jobs))
        del _upload_jobs[victim]


def _valid_id(job_id) -> bool:
    return (type(job_id) is str and 0 < str.__len__(job_id) <= 512
            and job_id == str.strip(job_id)
            and not any(unicodedata.category(ch).startswith("C") for ch in job_id))


def _clean_owner(owner_id):
    """Canonical owner id, None when absent, False when dirty."""
    if owner_id is None:
        return None
    if type(owner_id) is not str or str.__len__(owner_id) > 1024:
        return False
    cleaned = unicodedata.normalize("NFKC", owner_id)
    if (not cleaned or len(cleaned) > 200 or cleaned != str.strip(cleaned)
            or any(unicodedata.category(ch).startswith("C")
                   or unicodedata.category(ch) in ("Zl", "Zp")
                   or ch.isspace()
                   or 0xFE00 <= ord(ch) <= 0xFE0F
                   or 0xE0100 <= ord(ch) <= 0xE01EF
                   for ch in cleaned)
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


def _clean_warnings(value):
    if type(value) not in (list, tuple):
        return None
    if len(value) > _MAX_WARNINGS_IN:
        return None
    out = []
    for w in value:
        if type(w) is str:
            out.append(str.__getitem__(w, slice(0, _MAX_TEXT)))
            if len(out) >= _MAX_WARNINGS:
                break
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
                    if type(rk) is not str or not (0 < len(rk) <= 64):
                        return None
                    if rv is None or type(rv) is bool:
                        clean_row[rk] = rv
                    elif type(rv) is str:
                        clean_row[rk] = str.__getitem__(rv, slice(0, _MAX_TEXT))
                    elif _finite_nonneg(rv) or (type(rv) in (int, float)
                                                 and _finite_nonneg(-rv)):
                        clean_row[rk] = rv
                    else:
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
                value = _plain_str(value, _MAX_TEXT)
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
                        or any(unicodedata.category(c).startswith("C") for c in pk)
                        or not _finite_nonneg(pv)):
                    return None
                profile[pk] = pv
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


def _safe_copy(value, depth=0):
    """Bounded plain copy; poisoned legacy values cannot crash a read."""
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
        out = {}
        for k, v in list(dict.items(value))[:10000]:
            if type(k) is str:
                out[str.__getitem__(k, slice(0, 512))] = _safe_copy(v, depth + 1)
        return out
    if type(value) in (list, tuple):
        return [_safe_copy(v, depth + 1) for v in list(value)[:10000]]
    return None


@_locked
def create_upload_job(owner_id=None) -> str:
    owner = _clean_owner(owner_id)
    if owner is False:
        return ""
    _evict_for_capacity()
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
    logger.debug("Created upload job %s", job_id)
    return job_id


@_locked
def update_upload_job(job_id: str, owner_id=None, **fields) -> bool:
    if (not _valid_id(job_id) or job_id not in _upload_jobs
            or not _owner_allowed(_upload_jobs.get(job_id), owner_id)):
        logger.warning("Attempted to update non-existent job")
        return False
    cleaned = _validate_fields(fields)
    if cleaned is None:
        logger.warning("Rejected invalid job update fields: %s",
                       sorted(str(k)[:40] for k in fields))
        return False
    _upload_jobs[job_id].update(cleaned)
    logger.debug("Updated job %s: %s", job_id, list(cleaned))
    return True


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
    warnings = _clean_warnings(dict.get(result, "warnings", [])) or []
    status = dict.get(result, "status")
    stage = ("error" if completeness == "failed"
             or (type(status) is str and status == "error")
             else "done" if completeness == "complete" and not warnings
             else "done_with_warnings")
    counters = {key: dict.get(result, key) for key in _COUNTER_KEYS
                if dict.__contains__(result, key)
                and _nonneg_int(dict.get(result, key))}
    fields.pop("stage", None)
    fields.pop("completeness", None)
    fields.pop("counters", None)
    fields.pop("warnings", None)
    chunks = dict.get(result, "chunks")
    if _nonneg_int(chunks):
        fields.update(total_chunks=chunks, processed_chunks=chunks)
    return update_upload_job(job_id, owner_id=owner_id, stage=stage,
                             completeness=completeness, counters=counters,
                             warnings=warnings, **fields)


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
        logger.debug("Deleted job %s", job_id)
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
        try:
            job_time = datetime.fromisoformat(
                str.replace(started_at, 'Z', '+00:00'))
        except ValueError:
            continue
        if job_time.tzinfo is None:
            job_time = job_time.replace(tzinfo=timezone.utc)
        if (now - job_time).total_seconds() / 3600 > max_age_hours:
            to_remove.append(job_id)
    for job_id in to_remove:
        del _upload_jobs[job_id]
    if to_remove:
        logger.info("Cleaned up %d old jobs", len(to_remove))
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
