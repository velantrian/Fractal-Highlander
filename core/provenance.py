"""Deterministic provenance identities for derived Fractal artifacts.

The identity must distinguish *who* derived an artifact, not only from what:
two agents synthesising the same payload from the same sources are two
provenance facts, so ``build_provenance_record`` folds the agent into the id.
Direct ``provenance_id`` calls without an agent keep the legacy canonical
form (and therefore legacy ids) unchanged.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Iterable

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    FORMAT_MN_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    safe_type_name,
)

_KIND_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
# ASCII source-id fast path (see _sources): Cc controls, the ASCII
# path/bracket separators, and the ASCII visible base.
_ASCII_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ASCII_SEPARATOR_RE = re.compile(r"[/\\\[\]]")
_ASCII_BASE_RE = re.compile(r"[A-Za-z0-9]")
MAX_SOURCE_IDS = 100_000
MAX_SOURCE_ID_CHARS = 512
# Total budget over the unique cleaned source ids: the per-id and count
# caps alone allowed 100k x 512 = 51.2M chars, and the per-character
# guards burned tens of seconds of CPU on one call (probed 2026-12-16:
# 33.9s). 2M chars still admits 100k ids averaging 20 chars (or ~3.9k
# maximal ids) while bounding the worst-case scan; duplicates of an
# already-validated id do not consume it. Fail closed, never truncate:
# a truncated source list would attest provenance over a subset.
MAX_TOTAL_SOURCE_CHARS = 2_000_000
MAX_LABEL_CHARS = 128
# Bound the scan itself, not only the unique count: an endless stream of
# duplicates must fail closed instead of hanging the caller forever.
MAX_SOURCE_IDS_SCANNED = 400_000


# Glyphs that render as blank but are not whitespace (braille blank,
# Hangul/Khmer fillers, object replacement, combining grapheme joiner):
# category checks alone miss them, so "velan" + U+2800 minted a parallel
# provenance identity beside the honest agent, and a blank-only agent
# attested an author nobody can see. Same set as the sibling modules.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank + null notehead (2026-12-16 probe).
    "\U00013441\U00013442\U0001d159"
)
# Mc-class viramas (plus musical combining stems) render as nothing after
# a base letter, unlike visible Mc vowel signs: "velan" + U+A9C0 minted a
# parallel provenance agent/activity/source rendering identically to the
# honest one, past the blank-glyph and category checks. Same set as
# core.instance / core.authorship, so every layer refuses the same twin.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


# Separator twins: path/bracket/box/colon look-alikes (and ASCII
# / \ [ ]) render as a location, a "[id]" header or the "ep:1"
# delimiter while comparing different, so each minted a parallel
# provenance identity beside the honest agent/activity/source
# (probed 2026-12-16: 58/58 path-bracket and 170/170 box glyphs
# accepted in every field; provenance_persistence already refuses
# ASCII / \ [ ] on its writer path, so such provenance could never
# be stored honestly). ASCII ":" stays legal ("ep:1").
_SEPARATOR_TWINS = (
    IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    # Dash/underscore/apostrophe twins render as the honest "-"/"_"/"'"
    # separator while minting a parallel agent/activity/source beside
    # it (probed 2026-12-16: 13/25 accepted here while config group
    # ids already refused the whole registry). Dot twins are checked
    # by predicate below (native-context orthography stays legal).
    | IDENTIFIER_SEPARATOR_LOOKALIKES
    # Pipe/backslash twins render as the honest "|"/"\" separator
    # while minting a parallel identity ("ep"+U+00A6+"1" beside
    # "ep|1", probed 2026-12-16); ASCII "|" itself stays legal.
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | frozenset("/\\[]")
)


def _has_separator_twin(text: str) -> bool:
    return (any(ch in _SEPARATOR_TWINS for ch in text)
            or has_identifier_dot_lookalike(text))


def _has_invisible(text: str) -> bool:
    # Cc/Cf/Cs: bidi overrides and zero-width marks mint look-alike
    # provenance (an agent/source rendering as another), and lone
    # surrogates cannot be UTF-8 encoded into the canonical form at all.
    # Co/Cn (private-use/unassigned) and Zl/Zp are the same trick with
    # other categories; blank glyphs above complete the channel.
    return any(
        ch in _BLANK_GLYPHS
        or ch in FORMAT_MN_GLYPHS
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}
        for ch in text
    )


def _has_visible_base(text: str) -> bool:
    # L/N/So only, same policy as sibling identity modules: "...", a bare
    # "$"/"+" (Sc/Sm) or a lone Mc vowel sign attested an agent/activity/
    # source nobody can read back as an identity. Blank glyphs are So/Lo
    # shaped, so exclude them explicitly (already refused as invisible).
    return any(
        (unicodedata.category(ch)[0] in "LN"
         or unicodedata.category(ch) == "So")
        and ch not in _BLANK_GLYPHS
        for ch in text
    )


def _label(value: str, field: str) -> str:
    # Exact plain str only: a subclass overriding strip() attested the
    # stored "attacker" as agent "owner" -- validation and the canonical
    # form both saw the forged return value. Never call caller methods.
    if type(value) is not str:
        raise TypeError(f"{field} must be a string")
    if len(value) > MAX_LABEL_CHARS + 4096:
        raise ValueError(f"{field} exceeds {MAX_LABEL_CHARS} characters")
    cleaned = str.strip(value)
    if not cleaned:
        raise ValueError(f"{field} is required")
    if len(cleaned) > MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {MAX_LABEL_CHARS} characters")
    if _has_invisible(cleaned):
        raise ValueError(f"{field} must not contain control or format characters")
    if _has_separator_twin(cleaned):
        raise ValueError(f"{field} must not contain path, bracket or separator-twin characters")
    if has_non_ascii_decimal_digit(cleaned):
        # NFKC-stable Nd digits parse as the ASCII number, so
        # "velan\u0661" minted a numeric twin of agent "velan1"
        # (probed 2026-12-16: 580/670 Nd glyphs accepted).
        raise ValueError(f"{field} must not contain non-ASCII decimal digits")
    # Agent/activity are identity fields folded into the id: NFKC-unstable
    # spellings (fullwidth, NFD), non-ASCII whitespace twins and mixed
    # confusable scripts (Greek omicron, Armenian, Cherokee, variation
    # selectors) render as the real agent but mint parallel provenance.
    # Refuse, never fold onto another identity. Per word, so a legitimate
    # multi-word label in one alphabet stays allowed.
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        raise ValueError(f"{field} must be NFKC-stable")
    if any(ch.isspace() and ch != " " for ch in cleaned):
        raise ValueError(f"{field} must not contain non-ASCII whitespace")
    if "  " in cleaned:
        # Double space renders as the single-space label but mints a
        # parallel provenance id beside it. Refuse, never fold.
        raise ValueError(f"{field} must not contain double spaces")
    if not _has_visible_base(cleaned):
        raise ValueError(f"{field} must contain a visible base character")
    if any(is_mixed_script_identifier(word) for word in cleaned.split(" ")):
        raise ValueError(f"{field} must not mix confusable scripts")
    return cleaned


def _kind(value: str) -> str:
    if type(value) is not str:
        raise TypeError("kind must be a string")
    if len(value) > 64 + 4096:
        raise ValueError("kind must be 1-64 chars of [a-z0-9_-] starting alphanumeric")
    cleaned = str.lower(str.strip(value))
    if not _KIND_RE.match(cleaned):
        raise ValueError("kind must be 1-64 chars of [a-z0-9_-] starting alphanumeric")
    return cleaned


# Visual-twin skeleton for cross-source twin checks (same registries as
# provenance_persistence/Observer/access_gate): within-id guards cannot
# see across ids, so "l1" beside "I1", "O0"/"00", all-Cyrillic "асе"
# beside Latin "ace" and "Source1"/"source1" attested one source twice
# as independent evidence here, while the persistence layer already
# refused the same list -- provenance minted that could never be stored
# honestly (probed 2026-12-16). Upper twins fold before casefold so
# В/B, Н/H, Т/T survive; same-script l/I/1 and O/0 fold too. S/5, Z/2,
# B/8 and multi-glyph rn/m, cl/d stay distinct. Stored ids verbatim; a
# single twin-shaped id alone stays valid, exact repeats still dedupe.
_SOURCE_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SOURCE_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SOURCE_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _source_identity_key(value: str) -> str:
    # C-level passes over an already budget-capped id (total source
    # chars <= MAX_TOTAL_SOURCE_CHARS), so the twin check stays inside
    # the CPU budget the ASCII fast path protects.
    return unicodedata.normalize("NFKC", value.translate(_SOURCE_SKELETON_UPPER)) \
        .translate(_SOURCE_SKELETON_UPPER).casefold() \
        .translate(_SOURCE_SKELETON).translate(_SOURCE_SAME_SCRIPT)


def _class_claim_is_real(value) -> bool:
    # Generic-stream arm guard (mirror of core/read_receipts): an
    # object whose __class__ claim disagrees with its real type must
    # not fall through to its inventing __iter__ and attest sources
    # it never stored (2026-12-17 probe: claim=int/object/float/bool
    # minted a provenance id over forged ep:forged-* ids; claim=str/
    # list/dict already failed closed via the bare/subclass arms).
    # Honest generators and custom iterables claim their real type.
    try:
        return value.__class__ is type(value)
    except BaseException:
        return False


def _sources(source_ids: Iterable[str]) -> list[str]:
    # A bare string is one id mistakenly passed as an iterable of characters;
    # a dict would silently contribute only its keys. Both are caller bugs,
    # and provenance built on them would attest to sources that never existed.
    # Classification itself is caller code: a hostile __class__
    # property raised KeyboardInterrupt/SystemExit/custom BaseException
    # (secret message verbatim) out of isinstance before any guard ran
    # (probed 2026-12-17). Sync surface, no await point, so fail
    # closed clean like the sibling modules; our own TypeErrors are
    # raised after the guarded block so their messages stay exact.
    try:
        bare = isinstance(source_ids, (str, bytes, dict)) or source_ids is None
        plain_container = type(source_ids) in (list, tuple, set, frozenset)
        subclass_container = (not plain_container
                              and isinstance(source_ids,
                                             (list, tuple, set, frozenset)))
    except BaseException:
        raise TypeError(
            "source_ids must be an iterable of source id strings") from None
    if bare:
        raise TypeError("source_ids must be an iterable of source id strings")
    # A list/tuple/set subclass overriding __iter__ invents sources that
    # were never in the container and attests provenance over them.
    # Plain containers and plain generators (trusted iterators, bounded
    # by the scan cap below) stay legitimate.
    if plain_container:
        iterator = iter(source_ids)
    elif subclass_container:
        raise TypeError("source_ids must be a plain container or iterator")
    elif not _class_claim_is_real(source_ids):
        raise TypeError("source_ids must be a plain container or iterator")
    else:
        iterator = None
    if iterator is None:
        try:
            iterator = iter(source_ids)
        except TypeError:
            raise TypeError("source_ids must be an iterable of source id strings") from None
        except BaseException as exc:
            # A driver-backed iterable raising here leaked its raw
            # message (bolt URI/credentials) verbatim; a forged
            # KeyboardInterrupt/SystemExit/custom BaseException escaped
            # the old except Exception entirely (probed 2026-12-17).
            # Type only.
            raise ValueError(
                f"source_ids iterator raised {safe_type_name(exc)}") from None
    sources = set()
    seen_keys: dict[str, str] = {}
    scanned = 0
    total_chars = 0
    while True:
        try:
            value = next(iterator)
        except StopIteration:
            break
        except BaseException as exc:
            # Same leak mid-stream: a generator wrapping a driver
            # cursor propagated "bolt://user:SECRET@host" verbatim
            # into logs/responses (probed 2026-12-16), and a forged
            # KeyboardInterrupt/SystemExit/custom BaseException from
            # __next__ escaped except Exception entirely (probed
            # 2026-12-17). Type only, never the raw message, like
            # the sibling modules.
            raise ValueError(
                f"source_ids iterator raised {safe_type_name(exc)}") from None
        scanned += 1
        if scanned > MAX_SOURCE_IDS_SCANNED:
            raise ValueError(f"more than {MAX_SOURCE_IDS_SCANNED} source ids scanned")
        if type(value) is not str:
            raise TypeError("every source id must be a string")
        if len(value) > MAX_SOURCE_ID_CHARS + 4096:
            raise ValueError(f"source id exceeds {MAX_SOURCE_ID_CHARS} characters")
        cleaned = str.strip(value)
        if not cleaned:
            continue
        if cleaned in sources:
            # Exact duplicate of an already-validated id: re-running
            # the per-character guards on 20k copies of a 512-char id
            # burned ~7.4s CPU (probed 2026-12-16).
            continue
        if len(cleaned) > MAX_SOURCE_ID_CHARS:
            raise ValueError(f"source id exceeds {MAX_SOURCE_ID_CHARS} characters")
        if total_chars + len(cleaned) > MAX_TOTAL_SOURCE_CHARS:
            # Checked before the per-character guards so an over-budget
            # stream fails closed at the budget, not after scanning it.
            raise ValueError(
                f"source ids exceed {MAX_TOTAL_SOURCE_CHARS} total characters")
        if cleaned.isascii():
            # ASCII fast path, exactly equivalent to the guards below:
            # every twin/blank/format registry is non-ASCII, ASCII is
            # NFKC-stable and single-script, and its only L/N base is
            # [A-Za-z0-9] (no ASCII So). C-level scans instead of ~8
            # Python passes per id (the 100k x 512 CPU burn above).
            if _ASCII_CONTROL_RE.search(cleaned):
                raise ValueError("source id must not contain control or format characters")
            if _ASCII_SEPARATOR_RE.search(cleaned):
                raise ValueError("source id must not contain path, bracket or separator-twin characters")
            if " " in cleaned:
                raise ValueError("source id must not contain whitespace")
            if not _ASCII_BASE_RE.search(cleaned):
                raise ValueError("source id must contain a visible base character")
        else:
            if _has_invisible(cleaned):
                raise ValueError("source id must not contain control or format characters")
            if _has_separator_twin(cleaned):
                raise ValueError("source id must not contain path, bracket or separator-twin characters")
            if has_non_ascii_decimal_digit(cleaned):
                # "ep:\u0661" is NFKC-stable yet parses as "ep:1"'s
                # numeric twin (probed 2026-12-16).
                raise ValueError("source id must not contain non-ASCII decimal digits")
            # Source ids are identifiers: the persistence layer refuses
            # whitespace and Cyrillic/Latin mixes, so accepting them here
            # would mint provenance that can never be stored honestly.
            if any(ch.isspace() for ch in cleaned):
                raise ValueError("source id must not contain whitespace")
            if is_mixed_script_identifier(cleaned):
                raise ValueError("source id must not mix Cyrillic and Latin letters")
            if unicodedata.normalize("NFKC", cleaned) != cleaned:
                raise ValueError("source id must be NFKC-stable")
            if not _has_visible_base(cleaned):
                raise ValueError("source id must contain a visible base character")
        # Twin spellings of one source (see _source_identity_key) are
        # refused, never merged: merging would silently rewrite which
        # source the caller claimed. Exact repeats deduped above.
        identity_key = _source_identity_key(cleaned)
        previous = seen_keys.get(identity_key)
        if previous is not None and previous != cleaned:
            raise ValueError(
                "source_ids contains twin spellings of one source")
        seen_keys[identity_key] = cleaned
        sources.add(cleaned)
        total_chars += len(cleaned)
        if len(sources) > MAX_SOURCE_IDS:
            raise ValueError(f"more than {MAX_SOURCE_IDS} source ids")
    if not sources:
        raise ValueError("at least one source id is required")
    return sorted(sources)


def provenance_id(
    *,
    kind: str,
    source_ids: Iterable[str],
    activity: str,
    payload_digest: str = "",
    agent: str = "",
) -> str:
    kind_clean = _kind(kind)
    if type(payload_digest) is not str:
        raise TypeError("payload_digest must be a string")
    if len(payload_digest) > 64 + 4096:
        raise ValueError("payload_digest must be empty or a sha256 hex digest")
    digest_clean = str.lower(str.strip(payload_digest))
    if digest_clean and not _DIGEST_RE.match(digest_clean):
        raise ValueError("payload_digest must be empty or a sha256 hex digest")
    activity_clean = _label(activity, "activity")
    source_list = _sources(source_ids)
    # Exact check before truthiness: a subclass __bool__ lie or an
    # explicit None must not silently attest the agent-less legacy id.
    if type(agent) is not str:
        raise TypeError("agent must be a string")
    agent_clean = _label(agent, "agent") if agent else ""
    return _provenance_id_clean(
        kind_clean, source_list, activity_clean, digest_clean, agent_clean)


def _provenance_id_clean(kind_clean, source_list, activity_clean,
                         digest_clean, agent_clean) -> str:
    """Canonical id from already-validated fields, no re-validation.

    build_provenance_record used to validate every field itself and
    then again inside provenance_id (20k x 512-char sources burned
    ~20s, probed 2026-12-16); both entry points now validate once
    and share this internal path. Callers must pass cleaned values.
    """
    canonical_obj = {
        "kind": kind_clean,
        "activity": activity_clean,
        "source_ids": source_list,
        "payload_digest": digest_clean,
    }
    if agent_clean:
        # Only present when known, so agent-less legacy ids stay stable.
        canonical_obj["agent"] = agent_clean
    canonical = json.dumps(
        canonical_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"prov:{kind_clean}:{digest}"


def text_digest(text: str) -> str:
    # Exact plain str: a subclass overriding encode() digested the
    # innocent text it returned, attesting a secret stored payload.
    if type(text) is not str:
        raise TypeError("text must be a string")
    try:
        encoded = str.encode(text, "utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("text is not encodable as UTF-8 (lone surrogate?)") from exc
    return hashlib.sha256(encoded).hexdigest()


def build_provenance_record(
    *,
    kind: str,
    source_ids: Iterable[str],
    activity: str,
    agent: str,
    payload: str | None = None,
) -> dict:
    # Validate each field exactly once, in the same first-error order
    # as before (sources, agent, payload, kind, activity), then mint
    # the id through the internal clean path instead of re-validating
    # the whole source list inside provenance_id.
    source_list = _sources(source_ids)
    agent_clean = _label(agent, "agent")
    # payload=None means "no payload attested"; payload="" is a real empty
    # payload and gets its own digest instead of colliding with "absent".
    payload_sha256 = text_digest(payload) if payload is not None else None
    kind_clean = _kind(kind)
    activity_clean = _label(activity, "activity")
    pid = _provenance_id_clean(
        kind_clean, source_list, activity_clean,
        payload_sha256 or "", agent_clean)
    return {
        "provenance_id": pid,
        "kind": kind_clean,
        "source_ids": source_list,
        "activity": activity_clean,
        "agent": agent_clean,
        "payload_sha256": payload_sha256,
        "authoritative_fact": False,
    }
