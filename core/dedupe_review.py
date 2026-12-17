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

import hashlib
import re
import unicodedata
from functools import lru_cache
import uuid as _uuid
from collections import defaultdict
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    is_mixed_script_identifier,
    normalize_text,
)

MAX_ROWS = 100_000
MAX_ID_CHARS = 512
MAX_NAME_CHARS = 512
MAX_BODY_CHARS = 1_000_000
# Raw text may carry padding, but a 50 MB whitespace shell around "x" is
# not a 1-char episode: bound the raw scan before strip copies it.
MAX_RAW_BODY_CHARS = MAX_BODY_CHARS + 65_536
# Row count alone is not a bound: 100k streamed megabyte bodies would
# normalise/hash ~100 GB and retain every body while attesting a
# complete scan (30x~1 MB probed 2026-12-16: 2.55s, ~34.5 MB peak).
# Cap the total raw body chars actually scanned; crossing the budget
# stops the scan and attests truncated, never a silent partial.
MAX_TOTAL_BODY_CHARS = 32_000_000
# Same bound for identities/names: per-row caps alone allow
# 100k rows x 2 ids x 512 chars = 102M chars through ~13 Python
# per-char passes (ASCII id-512 ~77s/100k, Cyrillic ~200s, entity
# names worse; probed 2026-12-16). ASCII ids take a regex fast path
# and are not charged; non-ASCII id/name chars are charged to this
# total and crossing it attests truncated, never a silent partial.
# A legitimate 100k scan with ~20-char Cyrillic groups (~2M) is
# well under it.
MAX_TOTAL_NONASCII_ID_NAME_CHARS = 8_000_000
MAX_EXCLUDED_KEPT = 1_000
MAX_CONFLICTS_KEPT = 1_000
MAX_CANDIDATES_KEPT = 1_000
MAX_UUIDS_KEPT = 1_000
MAX_RAW_ID_CHARS = 4_096
# A real episode/entity row has a handful of fields; a row with
# thousands of keys was rescanned linearly per field lookup, so the
# bounded scan was bounded in rows but not in width (200 rows x 50k
# keys ~1.5s of key scanning, probed 2026-12-16). Same cap as
# read_receipts; wider rows are excluded honestly, never scanned.
MAX_ROW_KEYS = 128
# Blank glyphs render as nothing but are not whitespace/format, so the
# category checks below miss them ("personal\u2800" beside "personal").
# Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
# notehead (U+1D159, So) are the same: "a1<blank>" manufactured a
# duplicate of one episode and "unknown<blank>" slipped the exclusion.
# The lost sign U+13443 / real notehead U+1D158 are visible, stay legal.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) twin a stored name the same way; normalize_text
# strips them, so without this a stored "alice<filler>" was silently
# canonicalised onto "alice" instead of excluded.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mc viramas/musical stems render as nothing after a base letter, so
# "personal"+U+A9C0 minted an invisible twin partition and
# "unknown"+U+A9C0 slipped past the unknown exclusion; the other
# visible Mc vowel signs (e.g. U+093E in का) stay legitimate.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_invisible(value: str) -> bool:
    return any(
        ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
        or unicodedata.category(ch) in ("Co", "Cn")
        for ch in value)


def _has_mixed_script_token(value: str) -> bool:
    # A stored name word mixing confusable scripts ("аlice" with a
    # Cyrillic а, "Kelvin") is a look-alike twin of the clean name:
    # it minted its own clean candidate group beside "alice", and a
    # lone twin was neither candidate nor excluded — silent absence
    # in a report attesting a complete scan (probed 2026-12-16).
    # Per letter-token, so honest multi-word names whose each word is
    # one script ("Москва City", "Анна-Maria") stay legal. Checked on
    # the RAW stored name: normalize_text NFKC-folds K->k, which would
    # silently canonicalise the twin onto the clean name.
    token: list[str] = []
    for ch in value + " ":
        if unicodedata.category(ch)[0] in ("L", "M"):
            token.append(ch)
            continue
        if token and is_mixed_script_identifier("".join(token)):
            return True
        token = []
    return False


def _has_visible_base(value: str) -> bool:
    # Punctuation/currency alone ("...", "$") is not an identity, body
    # or name a reader can inspect; letters, numbers and symbols like
    # ☀/😀 are. Blank glyphs are excluded despite their Lo/So category.
    return any(
        ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        and unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                         "Nd", "Nl", "No", "So")
        for ch in value)


def _isinstance_safe(value, types) -> bool:
    # Classify by real type only: isinstance consults __class__, so a
    # hostile property raising KeyboardInterrupt/SystemExit/custom
    # BaseException escaped verbatim with its secret, and a spoofed
    # __class__=str/list/dict passed the check then crashed the
    # unbound base-class read with a raw TypeError (2026-12-17 probe:
    # _clean_id/_nonascii_charge/_RowStream). type() consults neither;
    # honest subclasses still pass and are read via the base class,
    # spoofs attest nothing.
    return issubclass(type(value), types)


def _class_claim_is_real(value) -> bool:
    # Generic-stream arm guard (mirror of core/read_receipts): an
    # object whose __class__ claim raises or disagrees with its real
    # type must not fall through to its inventing __iter__ and attest
    # rows it never stored. Honest generators/iterables claim their
    # real type and are unchanged.
    try:
        return value.__class__ is type(value)
    except BaseException:
        return False


class _RowStream:
    """Lazy bounded row source: never materialises the whole stream.

    Materialising retained every streamed body for the whole scan
    (groups only ever read uuids). List/tuple subclasses can invent
    rows via __iter__, so stored items are read through the base
    class; plain generators stay trusted and are pulled one by one.
    A stream dying mid-scan keeps the rows already read and says so.
    """

    def __init__(self, items, kind: str) -> None:
        if _isinstance_safe(items, (str, bytes, dict)) or items is None:
            raise TypeError(f"{kind} must be a list of dicts")
        self.truncated = False
        self.stream_error = False
        self.rows_scanned = 0
        self._stored = None
        self._iterator = None
        if _isinstance_safe(items, (list, tuple)):
            base = list if _isinstance_safe(items, list) else tuple
            stored = base.__getitem__(items, slice(None, MAX_ROWS + 1))
            self.truncated = len(stored) > MAX_ROWS
            self._stored = stored[:MAX_ROWS]
        else:
            if not _class_claim_is_real(items):
                raise TypeError(f"{kind} must be a list of dicts")
            try:
                self._iterator = iter(items)
            except BaseException:
                # Caller __iter__ is untrusted sync code: a forged
                # KeyboardInterrupt/SystemExit/custom BaseException
                # (or a secret-carrying RuntimeError) must not escape
                # verbatim past the caller's except Exception
                # (2026-12-17 probe). No await point, so no genuine
                # cancellation is swallowed.
                raise TypeError(f"{kind} must be a list of dicts") from None

    def __iter__(self):
        if self._stored is not None:
            for item in self._stored:
                self.rows_scanned += 1
                yield item
            return
        while True:
            try:
                item = next(self._iterator)
            except StopIteration:
                return
            except BaseException:
                # Same mirror mid-stream (2026-12-17 probe): forged
                # BaseException from caller next() degraded to the
                # honest stream_error/truncated attestation, exactly
                # like a dying stream's ordinary Exception.
                self.truncated = True
                self.stream_error = True
                return
            if self.rows_scanned >= MAX_ROWS:
                # One row past the cap proves truncation; exactly
                # MAX_ROWS rows is a complete scan, not a truncated one.
                self.truncated = True
                return
            self.rows_scanned += 1
            yield item


def _plain(value: str) -> str:
    # A str subclass can override strip/__eq__ and forge an identity
    # (Lying("evil").strip() == "personal"); rebuild from stored chars.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


_ASCII_ID_RE = re.compile(r"(?=.*[A-Za-z0-9])[^ \x00-\x1f\x7f/\\\[\]]+")
_ID_REFUSED_GLYPHS = frozenset(
    _BLANK_GLYPHS | _MC_VIRAMAS | _FORMAT_MN
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_SEPARATOR_LOOKALIKES
    | frozenset("/\\[]"))


@lru_cache(maxsize=4096)
def _nfkc_separator_twin(ch: str) -> bool:
    return (not ch.isascii()
            and any(c in ".:|_-/'\\"
                    for c in unicodedata.normalize("NFKC", ch)))


def _nonascii_charge(*values) -> int:
    """Raw non-ASCII chars in id/name fields, for the total budget.

    Read through the str base class: a subclass can forge isascii /
    __len__ and hide the scan cost it is about to impose.
    """
    total = 0
    for value in values:
        if _isinstance_safe(value, str) and not str.isascii(value):
            total += min(str.__len__(value), MAX_RAW_ID_CHARS)
    return total


def _clean_id(value) -> str | None:
    if not _isinstance_safe(value, str) or str.__len__(value) > MAX_RAW_ID_CHARS:
        return None
    plain = _plain(value)
    # Padding is not cleaned into the identity it imitates.
    if plain != plain.strip():
        return None
    cleaned = plain
    # Bidi/zero-width/control/surrogate chars mint visual twins of a real
    # uuid or group ("1\u202e" beside "1"); such an identity is excluded,
    # never silently cleaned into the twin it imitates. Zl/Zp and
    # internal whitespace do the same in logs and tables, and a
    # mixed-script look-alike ("pers\u043enal", "unkn\u043ewn") would
    # otherwise mint a parallel partition or slip past the "unknown"
    # exclusion below.
    if not cleaned or len(cleaned) > MAX_ID_CHARS:
        return None
    if cleaned.isascii():
        # Fast path, exactly equivalent: in ASCII the visible base is
        # [A-Za-z0-9], every invisible/lookalike registry is
        # non-ASCII, NFC is identity and mixed-script is impossible;
        # only whitespace/control and /\\[] are refused (the ~9
        # Python per-char passes cost ~294us on an id-512, probed
        # 2026-12-16).
        return cleaned if _ASCII_ID_RE.fullmatch(cleaned) else None
    if (cleaned != unicodedata.normalize("NFC", cleaned)
            or is_mixed_script_identifier(cleaned)):
        return None
    # One merged pass instead of ~9: invisible/blank/format glyphs,
    # whitespace, Cc/Cf/Cs/Zl/Zp/Co/Cn, path/box/colon/separator
    # lookalikes (render as the honest ASCII separators, minting a
    # parallel group/uuid), dot lookalikes and NFKC separator twins
    # are all refused, never folded; a visible base is required.
    visible = False
    for ch in cleaned:
        if ch in _ID_REFUSED_GLYPHS or ch.isspace():
            return None
        category = unicodedata.category(ch)
        if category in ("Cc", "Cf", "Cs", "Zl", "Zp", "Co", "Cn"):
            return None
        if _nfkc_separator_twin(ch):
            return None
        if category in ("Lu", "Ll", "Lt", "Lm", "Lo",
                        "Nd", "Nl", "No", "So"):
            visible = True
    if not visible or has_identifier_dot_lookalike(cleaned):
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


# Visual-twin identity, claim/grouping key only (stored ids verbatim):
# uuids "ep1"+"epI" or "epo"+"ep0" evaded the one-uuid-one-claim
# conflict below and attested two visually identical episodes, even
# manufacturing a duplicate candidate from one body; twin groups
# "o1"/"01" and twin entity names split one scope/name into two and
# hid the duplicate (2026-12-16 probe). The within-id mixed-script
# check cannot see across ids. Same registries as core/observer.py
# and core/access_gate.py: cross-script homoglyphs, then same-script
# l/I/1 and O/0; S/5, Z/2, B/8 and rn/m, cl/d stay distinct.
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


# Reserved synthetic group, compared by visual-twin identity key
# (mirror of queries/dedupe._UNKNOWN_KEY): exact casefold let the
# same-script twin "unkn0wn" attest as a real group instead of the
# unknown bucket (2026-12-16 probe).
_UNKNOWN_KEY = _identity_key("unknown")


class _Claims:
    """One uuid, one (group, content) claim; a second differing claim is
    an identity conflict and neither copy may speak in a candidate.
    A visual-twin uuid (same skeleton, different exact id) is likewise
    a conflict: the report cannot tell the twins apart, so neither
    speaks, whatever body/group each carries."""

    def __init__(self) -> None:
        # skeleton -> (exact uid, group, content_key)
        self.seen: dict[str, tuple[str, str, str]] = {}
        self.conflicts: list[str] = []
        self.conflict_total = 0
        self._conflicted: set[str] = set()
        self._conflicted_keys: set[str] = set()

    def _silence(self, uid: str) -> None:
        if uid not in self._conflicted:
            self._conflicted.add(uid)
            self.conflict_total += 1
            if len(self.conflicts) < MAX_CONFLICTS_KEPT:
                self.conflicts.append(uid)

    def claim(self, uid: str, group: str, content_key: str) -> bool:
        """True when this listing may speak (first or identical repeat)."""
        key = _identity_key(uid)
        if key in self._conflicted_keys:
            self._silence(uid)
            return False
        prior = self.seen.get(key)
        if prior is None:
            self.seen[key] = (uid, group, content_key)
            return True
        if prior == (uid, group, content_key):
            return True
        self._conflicted_keys.add(key)
        self._silence(prior[0])
        self._silence(uid)
        return False

    def speaks(self, uid: str) -> bool:
        return (uid not in self._conflicted
                and _identity_key(uid) not in self._conflicted_keys)


def _field(item: dict, key: str):
    # Stored pairs only, exact plain-str keys: a dict subclass get()
    # or an EqStr key with forged hash/eq must not invent a field.
    for stored_key, value in dict.items(item):
        if type(stored_key) is str and stored_key == key:
            return value
    return None


def episode_candidate_report(episodes: list[dict]) -> dict:
    stream = _RowStream(episodes, "episodes")
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    scope_labels: dict[tuple[str, str], str] = {}
    body_chars_scanned = 0
    normalized_chars_scanned = 0
    nonascii_id_chars_scanned = 0
    budget_truncated = False
    excluded = _Excluded()
    claims = _Claims()
    for item in stream:
        if not _isinstance_safe(item, dict):
            excluded.add(None, "NOT_A_DICT")
            continue
        try:
            # __class__ spoofs pass isinstance with no stored dict/str
            # behind them; the width/budget probes run before the
            # row try, so guard them here (probed 2026-12-16).
            if dict.__len__(item) > MAX_ROW_KEYS:
                excluded.add(None, "ROW_TOO_WIDE")
                continue
            text_probe = _field(item, "text")
            raw_chars = (min(str.__len__(text_probe), MAX_RAW_BODY_CHARS + 1)
                         if _isinstance_safe(text_probe, str) else 0)
            id_charge = _nonascii_charge(_field(item, "uuid"),
                                         _field(item, "group_id"))
        except Exception:
            excluded.add(None, "ROW_ERROR")
            continue
        if (nonascii_id_chars_scanned + id_charge
                > MAX_TOTAL_NONASCII_ID_NAME_CHARS):
            budget_truncated = True
            stream.rows_scanned -= 1
            break
        nonascii_id_chars_scanned += id_charge
        if body_chars_scanned + raw_chars > MAX_TOTAL_BODY_CHARS:
            # This row was pulled to prove more exists, but it is not
            # scanned and nothing beyond it is consumed.
            budget_truncated = True
            stream.rows_scanned -= 1
            break
        body_chars_scanned += raw_chars
        try:
            raw_uid = _clean_id(_field(item, "uuid"))
            uid = _canonical_uuid(raw_uid) if raw_uid is not None else None
            group = _clean_id(_field(item, "group_id"))
            text = _field(item, "text")
            body = (_plain(text).strip()
                    if _isinstance_safe(text, str)
                    and str.__len__(text) <= MAX_RAW_BODY_CHARS else "")
            # An invisible-only body is not an episode body; two of
            # them must not attest a duplicate candidate.
            # Normalize once: the visible-base check and the digest
            # share it (fingerprint(body) re-normalized the whole
            # body, doubling the cost of every large episode).
            normalized = normalize_text(body) if body else ""
            # The raw budget alone does not bound the work: NFKC
            # expands some glyphs many-fold (U+FDFA -> 18 chars), so
            # 800k raw chars became 14.4M normalized chars at ~200x
            # the ASCII cost while attesting truncated=False
            # (probed 2026-12-16). Charge the normalized length to
            # the same total budget; the crossing row is not
            # attested and nothing beyond it is consumed. One row's
            # expansion stays bounded by MAX_RAW_BODY_CHARS x 18.
            if (normalized_chars_scanned + len(normalized)
                    > MAX_TOTAL_BODY_CHARS):
                budget_truncated = True
                stream.rows_scanned -= 1
                body_chars_scanned -= raw_chars
                break
            normalized_chars_scanned += len(normalized)
            visible_body = bool(body) and _has_visible_base(normalized)
            if (uid is None or group is None or _identity_key(group) == _UNKNOWN_KEY
                    or not visible_body or len(body) > MAX_BODY_CHARS):
                excluded.add(uid, "MISSING_ID_GROUP_OR_BODY")
                continue
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        except Exception:
            excluded.add(None, "ROW_ERROR")
            continue
        if not claims.claim(uid, group, digest):
            excluded.add(uid, "IDENTITY_CONFLICT")
            continue
        # Only the uuid is kept: retaining the row retained its whole
        # body for the rest of the scan. A repeated listing of the same
        # episode must not manufacture a self-duplicate candidate.
        # Grouping key is the group skeleton (twin groups "o1"/"01"
        # are one scope for review, first exact label displayed), so
        # a twin scope cannot hide a duplicate from the report.
        scope_key = (_identity_key(group), digest)
        scope_labels.setdefault(scope_key, group)
        groups[scope_key].add(uid)
    candidates = []
    candidate_total = 0
    for scope_key, uuids in sorted(groups.items()):
        scope, digest = scope_labels[scope_key], scope_key[1]
        speaking = sorted(uid for uid in uuids if claims.speaks(uid))
        if len(speaking) < 2:
            continue
        candidate_total += 1
        if len(candidates) >= MAX_CANDIDATES_KEPT:
            continue
        candidates.append({
            "group_id": scope, "body_fingerprint": digest,
            "uuids": speaking[:MAX_UUIDS_KEPT],
            "uuid_total": len(speaking),
            "status": "REVIEW_ONLY", "authorized_to_delete": False,
            "warning": "equal body does not prove equal provenance, time or graph links",
        })
    return {"status": "READ_ONLY", "writes_performed": False,
            "candidate_groups": candidates, "candidate_total": candidate_total,
            "excluded": excluded.kept,
            "excluded_total": excluded.total,
            "identity_conflicts": claims.conflicts,
            "identity_conflict_total": claims.conflict_total,
            "rows_scanned": stream.rows_scanned,
            "body_chars_scanned": body_chars_scanned,
            "truncated": stream.truncated or budget_truncated,
            "stream_error": stream.stream_error}


def entity_candidate_report(entities: list[dict]) -> dict:
    stream = _RowStream(entities, "entities")
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    scope_labels: dict[tuple[str, str], tuple[str, str]] = {}
    nonascii_id_name_chars_scanned = 0
    budget_truncated = False
    excluded = _Excluded()
    claims = _Claims()
    for item in stream:
        if not _isinstance_safe(item, dict):
            excluded.add(None, "NOT_A_DICT")
            continue
        try:
            if dict.__len__(item) > MAX_ROW_KEYS:
                excluded.add(None, "ROW_TOO_WIDE")
                continue
            id_name_charge = _nonascii_charge(
                _field(item, "uuid"), _field(item, "group_id"),
                _field(item, "normalized_name"))
        except Exception:
            excluded.add(None, "ROW_ERROR")
            continue
        if (nonascii_id_name_chars_scanned + id_name_charge
                > MAX_TOTAL_NONASCII_ID_NAME_CHARS):
            # Entity names had no total budget at all: 100k raw
            # 2048-char names cost ~134-189s attesting complete
            # (probed 2026-12-16). Crossing row is not scanned.
            budget_truncated = True
            stream.rows_scanned -= 1
            break
        nonascii_id_name_chars_scanned += id_name_charge
        try:
            raw_uid = _clean_id(_field(item, "uuid"))
            uid = _canonical_uuid(raw_uid) if raw_uid is not None else None
            group = _clean_id(_field(item, "group_id"))
            raw_name = _field(item, "normalized_name")
            # Re-normalize: a stored name with zero-width/case variants is the
            # same candidate as its clean twin, not a different entity.
            # Invisible check on the RAW stored name: normalize_text now
            # strips Co/Cn/blank glyphs (fingerprint dedupe), so checking
            # after it would silently canonicalise a stored twin name
            # "alice<Co>" onto "alice" instead of excluding it here.
            raw_plain = _plain(raw_name) if _isinstance_safe(raw_name, str) else ""
            name = (normalize_text(raw_plain)
                    if _isinstance_safe(raw_name, str)
                    and str.__len__(raw_name) <= MAX_NAME_CHARS * 4 else "")
            if (uid is None or group is None or _identity_key(group) == _UNKNOWN_KEY
                    or not name or len(name) > MAX_NAME_CHARS
                    or not _has_visible_base(name)
                    or _has_invisible(raw_plain)
                    or _has_mixed_script_token(raw_plain)):
                excluded.add(uid, "MISSING_ID_GROUP_OR_NAME")
                continue
        except Exception:
            excluded.add(None, "ROW_ERROR")
            continue
        if not claims.claim(uid, group, name):
            excluded.add(uid, "IDENTITY_CONFLICT")
            continue
        # Skeleton grouping as in episode_candidate_report: twin
        # groups/names ("o1"/"01", Latin/Cyrillic "ace") are one
        # review scope, first exact labels displayed.
        scope_key = (_identity_key(group), _identity_key(name))
        scope_labels.setdefault(scope_key, (group, name))
        groups[scope_key].add(uid)
    all_candidates = []
    for scope_key, ids in sorted(groups.items()):
        group, name = scope_labels[scope_key]
        speaking = sorted(uid for uid in ids if claims.speaks(uid))
        if len(speaking) > 1:
            all_candidates.append(
                {"group_id": group, "normalized_name": name,
                 "uuids": speaking[:MAX_UUIDS_KEPT],
                 "uuid_total": len(speaking),
                 "status": "REVIEW_ONLY", "authorized_to_merge": False})
    candidate_total = len(all_candidates)
    candidates = all_candidates[:MAX_CANDIDATES_KEPT]
    return {"status": "READ_ONLY", "writes_performed": False,
            "candidate_groups": candidates, "candidate_total": candidate_total,
            "excluded": excluded.kept,
            "excluded_total": excluded.total,
            "identity_conflicts": claims.conflicts,
            "identity_conflict_total": claims.conflict_total,
            "rows_scanned": stream.rows_scanned,
            "truncated": stream.truncated or budget_truncated,
            "stream_error": stream.stream_error}
