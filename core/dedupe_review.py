"""Pure read-only candidate classification; never infer deletion authority.

Malformed rows are excluded with a reason, never coerced: ``12`` and
``"12"`` are different identities, ``True`` is not ``1``, and the same
uuid listed twice is one episode, not a duplicate of itself.

The scan is bounded: an endless iterable, megabyte identities/names or
fifty thousand malformed rows must not hang the caller or mint an
unbounded report. Truncation is reported, never silent.

One uuid, one claim: the same uuid listed under two groups, or with two
different bodies/names, is an identity conflict — neither copy speaks in
any candidate group, because the report cannot tell which listing is
the real episode. Look-alike identities (mixed-script homoglyphs,
internal whitespace, line/paragraph separators) are excluded, never
cleaned into the twin they imitate, and a hostile row or a dying row
stream degrades to an honest exclusion/truncation instead of killing
the whole report.
"""
from __future__ import annotations

import unicodedata
import uuid as _uuid
from collections import defaultdict
from core.text_utils import fingerprint, is_mixed_script_identifier, normalize_text

MAX_ROWS = 100_000
MAX_ID_CHARS = 512
MAX_NAME_CHARS = 512
MAX_BODY_CHARS = 1_000_000
# Raw text may carry padding, but a 50 MB whitespace shell around "x" is
# not a 1-char episode: bound the raw scan before strip copies it.
MAX_RAW_BODY_CHARS = MAX_BODY_CHARS + 65_536
MAX_EXCLUDED_KEPT = 1_000
MAX_CONFLICTS_KEPT = 1_000


def _rows(items, kind: str) -> tuple[list, bool, bool]:
    if isinstance(items, (str, bytes, dict)) or items is None:
        raise TypeError(f"{kind} must be a list of dicts")
    try:
        iterator = iter(items)
    except TypeError:
        raise TypeError(f"{kind} must be a list of dicts") from None
    rows = []
    truncated = False
    stream_error = False
    while True:
        if len(rows) >= MAX_ROWS:
            truncated = True
            break
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception:
            # A stream dying mid-scan keeps the rows already read; the
            # report says so instead of losing everything to the raise.
            truncated = True
            stream_error = True
            break
        rows.append(item)
    return rows, truncated, stream_error


def _plain(value: str) -> str:
    # A str subclass can override strip/__eq__ and forge an identity
    # (Lying("evil").strip() == "personal"); rebuild from stored chars.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _clean_id(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _plain(value).strip()
    # Bidi/zero-width/control/surrogate chars mint visual twins of a real
    # uuid or group ("1\u202e" beside "1"); such an identity is excluded,
    # never silently cleaned into the twin it imitates. Zl/Zp and
    # internal whitespace do the same in logs and tables, and a
    # mixed-script look-alike ("pers\u043enal", "unkn\u043ewn") would
    # otherwise mint a parallel partition or slip past the "unknown"
    # exclusion below.
    if (not cleaned or len(cleaned) > MAX_ID_CHARS
            or any(ch.isspace() for ch in cleaned)
            or any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
                   for ch in cleaned)
            or is_mixed_script_identifier(cleaned)):
        return None
    return cleaned


def _canonical_uuid(value: str) -> str:
    """A real UUID in another case/brace form is the same episode.

    Without this, ``ABC…`` beside ``abc…`` manufactured a self-duplicate
    candidate. Non-UUID ids keep their literal form (``"a"`` stays ``"a"``).
    """
    try:
        return str(_uuid.UUID(value))
    except (ValueError, AttributeError, TypeError):
        return value


class _Excluded:
    """Bounded exclusion list with an honest total."""

    def __init__(self) -> None:
        self.kept: list[dict] = []
        self.total = 0

    def add(self, uid, reason: str) -> None:
        self.total += 1
        if len(self.kept) < MAX_EXCLUDED_KEPT:
            self.kept.append({"uuid": uid, "reason": reason})


class _Claims:
    """One uuid, one (group, content) claim; a second differing claim is
    an identity conflict and neither copy may speak in a candidate."""

    def __init__(self) -> None:
        self.seen: dict[str, tuple[str, str]] = {}
        self.conflicts: list[str] = []
        self.conflict_total = 0
        self._conflicted: set[str] = set()

    def claim(self, uid: str, group: str, content_key: str) -> bool:
        """True when this listing may speak (first or identical repeat)."""
        if uid in self._conflicted:
            return False
        prior = self.seen.get(uid)
        if prior is None:
            self.seen[uid] = (group, content_key)
            return True
        if prior == (group, content_key):
            return True
        self._conflicted.add(uid)
        self.conflict_total += 1
        if len(self.conflicts) < MAX_CONFLICTS_KEPT:
            self.conflicts.append(uid)
        return False

    def speaks(self, uid: str) -> bool:
        return uid not in self._conflicted


def _field(item: dict, key: str):
    # dict.get unbound: a dict subclass overriding get must not raise
    # (leaking its message) or forge fields past the row checks.
    return dict.get(item, key)


def episode_candidate_report(episodes: list[dict]) -> dict:
    rows, truncated, stream_error = _rows(episodes, "episodes")
    groups: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    excluded = _Excluded()
    claims = _Claims()
    for item in rows:
        if not isinstance(item, dict):
            excluded.add(None, "NOT_A_DICT")
            continue
        try:
            raw_uid = _clean_id(_field(item, "uuid"))
            uid = _canonical_uuid(raw_uid) if raw_uid is not None else None
            group = _clean_id(_field(item, "group_id"))
            text = _field(item, "text")
            body = (_plain(text).strip()
                    if isinstance(text, str)
                    and len(text) <= MAX_RAW_BODY_CHARS else "")
            if (uid is None or group is None or group.casefold() == "unknown"
                    or not body or len(body) > MAX_BODY_CHARS):
                excluded.add(uid, "MISSING_ID_GROUP_OR_BODY")
                continue
            digest = fingerprint(body)
        except Exception:
            excluded.add(None, "ROW_ERROR")
            continue
        if not claims.claim(uid, group, digest):
            excluded.add(uid, "IDENTITY_CONFLICT")
            continue
        # First row wins per uuid: a repeated listing of the same episode
        # must not manufacture a self-duplicate candidate.
        groups[(group, digest)].setdefault(uid, item)
    candidates = []
    for (scope, digest), by_uuid in sorted(groups.items()):
        speaking = sorted(uid for uid in by_uuid if claims.speaks(uid))
        if len(speaking) < 2:
            continue
        candidates.append({
            "group_id": scope, "body_fingerprint": digest,
            "uuids": speaking,
            "status": "REVIEW_ONLY", "authorized_to_delete": False,
            "warning": "equal body does not prove equal provenance, time or graph links",
        })
    return {"status": "READ_ONLY", "writes_performed": False,
            "candidate_groups": candidates, "excluded": excluded.kept,
            "excluded_total": excluded.total,
            "identity_conflicts": claims.conflicts,
            "identity_conflict_total": claims.conflict_total,
            "rows_scanned": len(rows), "truncated": truncated,
            "stream_error": stream_error}


def entity_candidate_report(entities: list[dict]) -> dict:
    rows, truncated, stream_error = _rows(entities, "entities")
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    excluded = _Excluded()
    claims = _Claims()
    for item in rows:
        if not isinstance(item, dict):
            excluded.add(None, "NOT_A_DICT")
            continue
        try:
            raw_uid = _clean_id(_field(item, "uuid"))
            uid = _canonical_uuid(raw_uid) if raw_uid is not None else None
            group = _clean_id(_field(item, "group_id"))
            raw_name = _field(item, "normalized_name")
            # Re-normalize: a stored name with zero-width/case variants is the
            # same candidate as its clean twin, not a different entity.
            name = (normalize_text(raw_name)
                    if isinstance(raw_name, str)
                    and len(raw_name) <= MAX_NAME_CHARS * 4 else "")
            if (uid is None or group is None or group.casefold() == "unknown"
                    or not name or len(name) > MAX_NAME_CHARS):
                excluded.add(uid, "MISSING_ID_GROUP_OR_NAME")
                continue
        except Exception:
            excluded.add(None, "ROW_ERROR")
            continue
        if not claims.claim(uid, group, name):
            excluded.add(uid, "IDENTITY_CONFLICT")
            continue
        groups[(group, name)].add(uid)
    candidates = [{"group_id": group, "normalized_name": name,
                   "uuids": sorted(uid for uid in ids if claims.speaks(uid)),
                   "status": "REVIEW_ONLY", "authorized_to_merge": False}
                  for (group, name), ids in sorted(groups.items())
                  if sum(1 for uid in ids if claims.speaks(uid)) > 1]
    return {"status": "READ_ONLY", "writes_performed": False,
            "candidate_groups": candidates, "excluded": excluded.kept,
            "excluded_total": excluded.total,
            "identity_conflicts": claims.conflicts,
            "identity_conflict_total": claims.conflict_total,
            "rows_scanned": len(rows), "truncated": truncated,
            "stream_error": stream_error}
