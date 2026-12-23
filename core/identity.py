"""User <-> person identity link, scoped and never silently dropped.

The person entity is matched on (name, group_id): a same-named entity in
the knowledge/project partition must never become someone's identity.
Failures raise instead of returning the same None as success, and there
is no default person name — a caller that does not know who the user is
must not label them as somebody else.
"""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from typing import Any, Optional

from core.driver_bounds import bounded_await
from core.graphiti_client import get_graphiti_client
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    redact_credential_text,
    safe_type_name,
)

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 5/5 on the success path)
    # escaped verbatim with its message after the link was already
    # committed and attested, turning success into the logger's own
    # exception. Same guard as core.llm/core.memory_ops/
    # core.datetime_utils. The logger call itself is sync with no
    # await point, so no genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass


_MAX_LABEL_CHARS = 200
# Raw cap before strip: a multi-megabyte padding shell around a short
# label is refused, not scanned; small honest padding still works.
_MAX_RAW_CHARS = 1024
# A hung driver must not hang identity linking (and every caller queued
# behind the lock below) forever.
_QUERY_TIMEOUT_SECONDS = 60.0
# Serialises ensure calls in-process: two concurrent ensures for the
# same person under different users must not both observe "no other
# user" and both link. Cross-process races still need a DB constraint.
_ENSURE_LOCK = asyncio.Lock()


# Blank glyphs that render as nothing or a placeholder yet are not
# category C*: braille blank, object replacement, Hangul/Khmer fillers.
# "personal"+U+2800 read as the real partition while being a parallel
# one, and a name of fillers alone attested an invisible person.
# (U+3164/U+FFA0 NFKC-fold to U+1160, already in the set.)
# Egyptian full/half blank (U+13441/U+13442, Lo — so they also passed
# the visible-basis check and a blank alone attested an unreadable
# person) and the musical null notehead (U+1D159, So) render as
# nothing too: "Велан"+U+13441 minted a parallel person and a driver
# uuid carrying one was attested. Visible Egyptian lost sign U+13443
# and the real notehead U+1D158 stay legitimate.
_BLANK_GLYPHS = frozenset(
    "\u115f\u1160\u17b4\u17b5\u2800\u303f\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")

# Mc-category viramas / musical stems render invisibly on a Latin or
# Cyrillic base (same set as config/instance/authorship): "personal"
# or "Велан" plus one minted a parallel partition/person, and a driver
# uuid carrying one was attested. Visible Mc vowel signs (e.g. U+093E)
# stay legitimate in honest names.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible_twin_char(ch: str) -> bool:
    """Variation selectors / CGJ / enclosing marks: invisible twins.

    Category Cf (ZWJ, bidi) is already refused as control; VS are Mn
    and enclosing marks are Me, so they slipped through and minted a
    person/uuid that renders identically to the real one. Honest
    combining vowel marks (Mn in many scripts) stay allowed in names.
    Blank glyphs (So/Lo/Mn fillers) are the same twin by rendering.
    """
    o = ord(ch)
    return (
        0xFE00 <= o <= 0xFE0F
        or 0xE0100 <= o <= 0xE01EF
        or o == 0x034F
        or ch in _BLANK_GLYPHS
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) == "Me"
    )


def _has_visible_basis(value: str) -> bool:
    """A label needs a letter/digit: "///" or "..." is not an identity."""
    return any(unicodedata.category(ch)[0] in "LN" for ch in value)


def _plain(value: Any) -> Optional[str]:
    """Rebuild a str without subclass hooks (lying strip/len/format).

    Length is read through the base class first, so an oversized value
    is refused before any copy is made.
    """
    # Real type only: isinstance() consults a hostile __class__
    # property (probed 2026-12-17: KeyboardInterrupt/SystemExit/custom
    # BaseException with a secret escaped verbatim through the public
    # labels, and a __class__=str spoof hit str.__len__ as raw
    # TypeError). Honest str subclasses still pass, read via base.
    if not issubclass(type(value), str):
        return None
    if str.__len__(value) > _MAX_RAW_CHARS:
        return None
    return str.__getitem__(value, slice(None))


def _clean_label(value: Any, field: str) -> str:
    plain = _plain(value)
    if plain is None:
        raise ValueError(f"{field} is required for identity")
    # Canonical form first: NFD/fullwidth twins must land on the same
    # identity instead of minting a parallel person/user partition.
    cleaned = unicodedata.normalize("NFKC", plain).strip()
    if not cleaned or len(cleaned) > _MAX_LABEL_CHARS:
        raise ValueError(f"{field} is required for identity")
    if any(
        unicodedata.category(ch).startswith("C")
        or unicodedata.category(ch) in ("Zl", "Zp")
        or _is_invisible_twin_char(ch)
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain control characters")
    if not _has_visible_basis(cleaned):
        raise ValueError(f"{field} must contain a letter or digit")
    if field == "person_name":
        # Whitespace runs fold to one space: "Велан  Velan" was a
        # parallel person beside "Велан Velan" (2026-12-16 probe),
        # the double-space twin provenance/viz already refuse.
        cleaned = " ".join(cleaned.split())
        # Per word, so an honest bilingual name ("Велан Velan") stays
        # allowed while a homoglyph twin word ("Vеlan" with Cyrillic
        # е) cannot mint a parallel person.
        if any(is_mixed_script_identifier(word) for word in cleaned.split()):
            raise ValueError(f"{field} must not mix scripts within a word")
        # Box/block and colon twins ("Велан"+U+2500+"x", "Велан"+U+2236+"x")
        # render as the honest dash/colon name while minting a parallel
        # person (probed 2026-12-16: 170/170 box, colon twins accepted);
        # honest ASCII punctuation in a name stays legal.
        # Pipe/backslash twins ("Велан"+U+00A6+"x", U+2216) render as
        # the honest "|"/"\\" separator while minting a parallel
        # person, and non-ASCII Nd digits ("Велан"+U+0661) parse as
        # the ASCII number beside "Велан1" (probed 2026-12-16: all 13
        # registry glyphs and Nd digits accepted in every field; this
        # guard never imported the central registry authorship and
        # memory_doctor already use). Refuse, never canonicalise.
        if any(ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               or ch in IDENTIFIER_COLON_LOOKALIKES
               or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
               or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
               or ch in "/\\[]"
               for ch in cleaned) \
                or has_identifier_dot_lookalike(cleaned) \
                or has_non_ascii_decimal_digit(cleaned):
            # Dash/underscore/apostrophe and dot twins mint a parallel
            # person beside the honest "Anne-Marie"/"O'Neil" spelling,
            # and ASCII brackets/slashes forge "[id]" headers (probed
            # 2026-12-16: "[velan]/x" attested as a person). Visibly
            # distinct lenticular brackets stay legal in a name.
            raise ValueError(f"{field} must not contain separator look-alikes")
    else:
        # Identifiers are compact: internal whitespace (incl. NBSP, which
        # NFKC folds to a plain space) would mint a look-alike partition.
        if any(ch.isspace() for ch in cleaned):
            raise ValueError(f"{field} must not contain whitespace")
        if is_mixed_script_identifier(cleaned):
            raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
        # Pipe/backslash twins ("velan"+U+00A6+"x" beside the legal
        # "velan|x", U+2216 beside the refused honest backslash) and
        # non-ASCII Nd digits ("velan"+U+0661 beside "velan1") mint a
        # parallel user/partition (probed 2026-12-16: all 13 registry
        # glyphs accepted; central registry, imported whole).
        if any(ch in "/[]\\"
               or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
               or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               or ch in IDENTIFIER_COLON_LOOKALIKES
               or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
               or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
               for ch in cleaned) \
                or has_identifier_dot_lookalike(cleaned) \
                or has_non_ascii_decimal_digit(cleaned):
            # Bracket/backslash/slash ids (incl. look-alike shapes: big
            # solidus, lenticular brackets) forge rendered "[id] ..."
            # block headers and path-like partitions elsewhere; box/block
            # and colon twins ("velan"+U+2500/U+2236+"x", probed
            # 2026-12-16: 166/170 box accepted) mint a parallel
            # user/partition rendering as the honest dash/colon id.
            # ASCII slash now matches instance/authorship/config, which
            # already refused it; honest ":"/"-"/"@"/"." stay legal.
            raise ValueError(f"{field} must not contain brackets or backslash")
    return cleaned


# Visual-twin identity (same local registry as core/access_gate.py
# and the other neighbour modules): cross-script homoglyphs, then
# same-script l/I/1 and O/0; S/5, Z/2, B/8 and rn/m, cl/d stay
# distinct. This module had no skeleton at all, so user="ace" with
# person="асе", person_name="ace асе", user="persona1" with
# group="personal" all linked, and the exact-match Cypher minted
# parallel ace/асе persons and Personal/personal partitions across
# calls (probed 2026-12-16). Stored labels stay verbatim; a twin
# pair is refused, never folded into the identity it imitates.
_SKELETON_LOWER_PAIRS = (
    ("а", "a"), ("е", "e"), ("о", "o"), ("р", "p"),
    ("с", "c"), ("у", "y"), ("х", "x"), ("ѕ", "s"),
    ("і", "i"), ("ј", "j"), ("һ", "h"),
    ("α", "a"), ("ο", "o"), ("ρ", "p"), ("τ", "t"),
    ("υ", "u"), ("χ", "x"), ("ι", "i"), ("κ", "k"),
    ("ν", "v"), ("ω", "w"), ("ε", "e"), ("η", "n"),
)
_SKELETON_UPPER_PAIRS = (
    ("А", "A"), ("В", "B"), ("Е", "E"), ("К", "K"),
    ("М", "M"), ("Н", "H"), ("О", "O"), ("Р", "P"),
    ("С", "C"), ("Т", "T"), ("Х", "X"), ("Ѕ", "S"),
    ("І", "I"), ("Ј", "J"),
    ("Α", "A"), ("Β", "B"), ("Ε", "E"), ("Η", "H"),
    ("Ι", "I"), ("Κ", "K"), ("Μ", "M"), ("Ν", "N"),
    ("Ο", "O"), ("Ρ", "P"), ("Τ", "T"), ("Χ", "X"),
    ("Ζ", "Z"),
)
_SAME_SCRIPT_PAIRS = (("l", "1"), ("i", "1"), ("o", "0"))
_SKELETON = str.maketrans(dict(_SKELETON_LOWER_PAIRS))
_SKELETON_UPPER = str.maketrans(
    {**IDENTITY_RARE_GLYPH_SKELETON, **dict(_SKELETON_UPPER_PAIRS)})
_SAME_SCRIPT = str.maketrans(dict(_SAME_SCRIPT_PAIRS))
# Cypher toLower is not Python casefold: align the casefold-only
# folds that can appear in a cleaned label (ß->ss, final sigma,
# long s) so the in-query skeleton matches _identity_key.
_CYPHER_CASEFOLD_PAIRS = (("ß", "ss"), ("ς", "σ"), ("ſ", "s"))
# Pipe/backslash twins and non-ASCII Nd digits fold in the skeleton
# too, so a twin stored before this guard (or by another writer)
# blocks the honest link instead of sitting beside it. The whole
# pipe/backslash registry folds onto "|": an honest backslash is
# refused in every identity field, so "|" is the only honest glyph
# in the class and no honest/honest collision is possible. Nd digits
# fold onto their ASCII value. Cypher has no category test, so the
# Nd glyphs are enumerated for the replace chain: every non-ASCII
# Nd glyph sits in a run of ten consecutive digits 0-9 (67 runs,
# 670 glyphs, verified against unicodedata 2026-12-16), and the
# Python key folds through the same table so the two skeletons
# match by construction. New inputs are refused outright in
# _clean_label; this fold is legacy defence only.
_ND_DIGIT_RUN_STARTS = (
    0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6,
    0xC66, 0xCE6, 0xD66, 0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090,
    0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0,
    0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50,
    0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136,
    0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x11730,
    0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60,
    0x16AC0, 0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6,
    0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950, 0x1FBF0,
)
_PIPE_ND_SKELETON_PAIRS = tuple(
    (glyph, "|")
    for glyph in sorted(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES)
) + tuple(
    (chr(start + offset), str(offset))
    for start in _ND_DIGIT_RUN_STARTS for offset in range(10)
)
_PIPE_ND_SKELETON = str.maketrans(dict(_PIPE_ND_SKELETON_PAIRS))


def _identity_key(value: str) -> str:
    return value.translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT) \
        .translate(_PIPE_ND_SKELETON)


def _cypher_skeleton_expr(expr: str) -> str:
    """Cypher expression computing _identity_key(expr) in-query.

    Same order as Python: upper homoglyphs first, then lowercasing,
    then lower homoglyphs and same-script folds. Computing it in
    the query (instead of a stored skeleton property) also catches
    entities/users written before this guard or by other writers,
    which carry no skeleton key to compare against.
    """
    for src, dst in (*IDENTITY_RARE_GLYPH_SKELETON.items(),
                     *_SKELETON_UPPER_PAIRS):
        expr = f"replace({expr}, '{src}', '{dst}')"
    expr = f"toLower({expr})"
    for src, dst in (*_CYPHER_CASEFOLD_PAIRS, *_SKELETON_LOWER_PAIRS,
                     *_SAME_SCRIPT_PAIRS, *_PIPE_ND_SKELETON_PAIRS):
        expr = f"replace({expr}, '{src}', '{dst}')"
    return expr


def _is_twin(a: str, b: str, *, allow_case_only: bool = False) -> bool:
    if a == b:
        return False
    # user "ace" for person "Ace" is the honest capitalisation
    # convention, not a parallel person; every other field pair
    # treats a case twin as a twin (Personal/personal partition).
    if allow_case_only and a.casefold() == b.casefold():
        return False
    return _identity_key(a) == _identity_key(b)


def _check_cross_field(user_id: str, person_name: str,
                       group_id: str) -> None:
    words = person_name.split()
    for i, word in enumerate(words):
        if any(_is_twin(word, other) for other in words[i + 1:]):
            raise ValueError(
                "person_name must not contain visual-twin words")
        if _is_twin(user_id, word, allow_case_only=True):
            raise ValueError(
                "user_id must not be a visual twin of person_name")
        if _is_twin(group_id, word):
            raise ValueError(
                "group_id must not be a visual twin of person_name")
    if _is_twin(user_id, person_name, allow_case_only=True):
        raise ValueError("user_id must not be a visual twin of person_name")
    if _is_twin(user_id, group_id):
        raise ValueError("user_id must not be a visual twin of group_id")
    if _is_twin(person_name, group_id):
        raise ValueError(
            "person_name must not be a visual twin of group_id")


def _record_field(record: Any, key: str) -> Any:
    """Read one driver-record field without dict-subclass forgery.

    Plain dicts and dict subclasses are read through the base class;
    real driver Record objects keep their own ``get`` (their values are
    still exact-type validated by the caller).
    """
    # Real type only (same hostile-__class__ probe): isinstance()
    # leaked the forged BaseException, __class__=dict spoof hit
    # dict.get as raw TypeError instead of the no-getter None.
    if issubclass(type(record), dict):
        return dict.get(record, key)
    try:
        getter = getattr(record, "get", None)
        if not callable(getter):
            return None
        return getter(key)
    except BaseException:
        # A raising driver-record getter is an inconsistent answer,
        # not a raw exception (with driver detail) for the caller.
        # BaseException, not Exception (probed 2026-12-17): a sync
        # getter has no await point, so even KeyboardInterrupt /
        # CancelledError here is forged driver code escaping verbatim
        # with its secret-bearing message past except Exception.
        raise LookupError(
            "personal identity entity could not be linked") from None


def _validated_link_facts(result: Any) -> tuple[int, int, str]:
    """Exact-validate the single link record; never attest a guess.

    A fractional/negative/string/None count, a missing or dirty uuid,
    zero or several records are an inconsistent driver answer, not a
    successful link (``int(0.9) == 0`` used to hide a real conflict).
    """
    try:
        records = getattr(result, "records", None)
    except BaseException:
        # Sync property, no await point: forged BaseException too
        # (probed 2026-12-17, escaped verbatim with its secret).
        raise LookupError(
            "personal identity entity could not be linked") from None
    if type(records) not in (list, tuple) or len(records) != 1:
        raise LookupError("personal identity entity could not be linked")
    record = records[0]
    counts = []
    for key in ("other_users", "other_persons"):
        value = _record_field(record, key)
        if type(value) is not int or not 0 <= value <= 10**9:
            raise LookupError("personal identity entity could not be linked")
        counts.append(value)
    uuid = _plain(_record_field(record, "uuid"))
    if counts[0] or counts[1]:
        # Conflict: the conditional write never ran, so a missing
        # uuid is honest here; the caller raises the conflict.
        # A present uuid is still not attested as a link.
        return counts[0], counts[1], uuid or ""
    if (
        uuid is None
        or not uuid
        or uuid != uuid.strip()
        or len(uuid) > _MAX_LABEL_CHARS
        or unicodedata.normalize("NFKC", uuid) != uuid
        or is_mixed_script_identifier(uuid)
        or not _has_visible_basis(uuid)
        or has_identifier_dot_lookalike(uuid)
        # A uuid carrying a pipe/backslash twin or an Nd digit was
        # attested as the identity link (probed 2026-12-16).
        or has_non_ascii_decimal_digit(uuid)
        or any(
            unicodedata.category(ch).startswith("C")
            or unicodedata.category(ch) in ("Zl", "Zp", "Mn", "Me")
            or _is_invisible_twin_char(ch)
            or ch.isspace()
            or ch in "/[]\\"
            or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES
            or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
            or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
            for ch in uuid
        )
    ):
        raise LookupError("personal identity entity could not be linked")
    return counts[0], counts[1], uuid


def _driver_error(exc: BaseException) -> RuntimeError:
    # Raw driver/client text carried the bolt URI with its password
    # into callers/logs (2026-12-16 probe); keep a bounded, redacted,
    # single-line detail so the failure stays diagnosable.
    try:
        raw = str(exc)
    except BaseException:
        # A hostile __str__ must not replace the sanitised failure
        # with its own secret-bearing BaseException (2026-12-17).
        return RuntimeError(
            f"identity link failed ({safe_type_name(exc)})")
    if type(raw) is not str:
        raw = str.__getitem__(
            raw, slice(0, min(str.__len__(raw), 512)))
    text = raw[:512]
    # Central redactor: the local two-regex copy leaked quoted/
    # multi-word passphrases, prefixed keys, auth headers and
    # homoglyph/fullwidth spellings (probed 2026-12-17).
    text = redact_credential_text(text)
    text = "".join(ch if ch.isprintable() else "?" for ch in text)[:160]
    return RuntimeError(f"identity link failed: {text}")


class _SanitisedDriverError(RuntimeError):
    """Already-sanitised failure; the outer arm must not rewrap it."""


def _driver_sync(thunk):
    # Evaluate a sync driver surface separately from the bounded
    # await (probed 2026-12-17, mirroring authorship): inline
    # argument evaluation let get_graphiti_client()/ensure_ready()/
    # graphiti.driver/execute_query() raise KeyboardInterrupt/
    # SystemExit/custom BaseException verbatim with the secret, a
    # forged sync CancelledError masquerade as outer cancellation,
    # and a sync TimeoutError masquerade as budget expiry though no
    # call was ever attempted. No await point here, so every raise
    # is driver code; honest Exceptions keep the redacted detail.
    try:
        return thunk()
    except BaseException as exc:
        # Real type only: an exception subclass with a hostile
        # __class__ property made isinstance() itself raise the
        # forged BaseException with its secret (probed 2026-12-17),
        # escaping the sanitiser this arm exists to apply.
        if issubclass(type(exc), Exception) and not issubclass(
                type(exc), (TimeoutError, asyncio.CancelledError)):
            raise _SanitisedDriverError(
                str(_driver_error(exc))) from None
        raise _SanitisedDriverError(
            f"identity link failed ({safe_type_name(exc)})") from None


_LINK_CYPHER_CACHE: dict[bool, str] = {}


def _link_cypher(personal_literal: bool) -> str:
    """The link query, built once per variant and reused verbatim.

    Only two variants exist (literal 'personal' vs $group_id param),
    but the skeleton chain is ~1,021 replace() calls per expression
    and six expressions per query: rebuilding minted a fresh
    118,545-char query and burned ~7 ms on every ensure (probed
    2026-12-17, fake driver), before the driver even parsed it.
    The cached text is byte-identical to the per-call build; the
    key is a strict bool so no caller value can poison the cache.
    """
    key = personal_literal is True
    cached = _LINK_CYPHER_CACHE.get(key)
    if cached is not None:
        return cached
    built = _build_link_cypher(key)
    _LINK_CYPHER_CACHE[key] = built
    return built


def _build_link_cypher(personal_literal: bool) -> str:
    # The default personal partition is matched by its literal group_id
    # 'personal' (Codex contract); an explicit or configured partition
    # stays a parameter. One query template either way, so the conflict
    # checks below cannot drift between the two forms.
    group_expr = "'personal'" if personal_literal else "$group_id"
    # No skeleton params: the query computes the skeleton on both
    # sides (twin candidate and the $param/literal it would twin),
    # so the driver parameter contract is unchanged.
    # Conflict/duplicate counts are read BEFORE any write and the
    # MERGEs run only inside the no-conflict FOREACH: a refused link
    # must not mint orphan User/Entity nodes or stamp a uuid onto
    # someone else's person. count(DISTINCT ...) because the
    # OPTIONAL MATCHes cartesian-multiply rows. The twin scans
    # compute the skeleton in-query, so a parallel ace/асе person,
    # Personal/personal partition or twin user minted by an earlier
    # call (or another writer, with no stored skeleton key) blocks
    # the write and surfaces as a conflict count; an exact
    # re-ensure of the same user/person/partition is excluded.
    return ("""
        OPTIONAL MATCH (existing:Entity {name: $person_name, group_id: __GROUP__})
        OPTIONAL MATCH (other:User)-[:IS]->(existing)
        WHERE other.user_id <> $user_id
        OPTIONAL MATCH (self:User {user_id: $user_id})-[:IS]->(other_person:Entity)
        WHERE other_person.name <> $person_name
           OR coalesce(other_person.group_id, '') <> __GROUP__
        OPTIONAL MATCH (twin_user:User)
        WHERE twin_user.user_id <> $user_id
          AND __SKEL_TWIN_USER__ = __SKEL_USER__
        OPTIONAL MATCH (twin_entity:Entity)
        WHERE NOT (twin_entity.name = $person_name
                   AND coalesce(twin_entity.group_id, '') = __GROUP__)
          AND __SKEL_TWIN_NAME__ = __SKEL_PERSON__
          AND __SKEL_TWIN_GROUP__ = __SKEL_GROUP__
        WITH count(DISTINCT existing) AS matches,
             count(DISTINCT other) AS other_users,
             count(DISTINCT other_person) AS other_persons,
             count(DISTINCT twin_user) AS twin_users,
             count(DISTINCT twin_entity) AS twin_entities
        FOREACH (_ IN CASE WHEN matches <= 1 AND other_users = 0
                                AND other_persons = 0
                                AND twin_users = 0 AND twin_entities = 0
                           THEN [1] ELSE [] END |
            MERGE (u:User {user_id: $user_id})
            MERGE (p:Entity {name: $person_name, group_id: __GROUP__})
            SET p.created_at = coalesce(p.created_at, datetime()),
                p.summary = coalesce(p.summary, ''),
                p.uuid = coalesce(p.uuid, randomUUID())
            MERGE (u)-[:IS]->(p))
        WITH other_users + twin_users AS other_users,
             other_persons + twin_entities AS other_persons
        OPTIONAL MATCH (linked:Entity {name: $person_name, group_id: __GROUP__})
        WITH other_users, other_persons,
             CASE WHEN count(linked) = 1
                  THEN head(collect(linked.uuid)) ELSE null END AS uuid
        RETURN other_users AS other_users,
               other_persons AS other_persons,
               uuid AS uuid
        """.replace("__GROUP__", group_expr) \
        .replace("__SKEL_TWIN_USER__",
                 _cypher_skeleton_expr("twin_user.user_id")) \
        .replace("__SKEL_TWIN_NAME__",
                 _cypher_skeleton_expr("twin_entity.name")) \
        .replace("__SKEL_TWIN_GROUP__",
                 _cypher_skeleton_expr(
                     "coalesce(twin_entity.group_id, '')")) \
        .replace("__SKEL_USER__", _cypher_skeleton_expr("$user_id")) \
        .replace("__SKEL_PERSON__",
                 _cypher_skeleton_expr("$person_name")) \
        .replace("__SKEL_GROUP__", _cypher_skeleton_expr(group_expr)))


async def ensure_user_identity_entity(
    user_id: str,
    person_name: str,
    *,
    group_id: Optional[str] = None,
) -> dict[str, Any]:
    """Ensure (u:User)-[:IS]->(p:Entity) inside the personal partition.

    Raises ValueError for missing/invalid labels, RuntimeError when the
    person is already another user's identity or this user already has a
    different identity (identity is not silently shared or multiplied),
    LookupError when the link query returns no record (e.g. duplicate
    same-named entities in the partition — never pick one silently),
    and propagates driver failures. Returns the link facts on success.
    An existing entity keeps its uuid; only a missing one is minted.
    """
    user_id = _clean_label(user_id, "user_id")
    person_name = _clean_label(person_name, "person_name")
    explicit_group = group_id is not None
    if group_id is None:
        from core.config import get_config

        group_id = get_config().memory.personal_group_id
    group_id = _clean_label(group_id, "group_id")
    _check_cross_field(user_id, person_name, group_id)

    personal_literal = not explicit_group and group_id == "personal"
    params = {} if personal_literal else {"group_id": group_id}
    cypher = _link_cypher(personal_literal)

    # Client acquisition is a driver boundary too: a hung ensure_ready
    # hung identity linking forever and a raising one leaked its raw
    # message (bolt URI + password, 2026-12-16 probe). Bound and
    # sanitise both steps; cancellation still propagates.
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError hung wait_for forever -- the query
    # case while holding _ENSURE_LOCK, blocking every later ensure --
    # or returned after the budget and attested a linked identity.
    # The abandoned call is discarded, never attested.
    try:
        graphiti = await bounded_await(
            _driver_sync(lambda: get_graphiti_client().ensure_ready()),
            timeout=_QUERY_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        raise
    except (TimeoutError, asyncio.TimeoutError):
        raise TimeoutError("identity link timed out") from None
    except BaseException as exc:
        if type(exc) is _SanitisedDriverError:
            raise
        raise _driver_error(exc) from None
    async with _ENSURE_LOCK:
        try:
            result = await bounded_await(
                _driver_sync(lambda: graphiti.driver.execute_query(
                    cypher,
                    user_id=user_id,
                    person_name=person_name,
                    **params,
                )),
                timeout=_QUERY_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            raise
        except (TimeoutError, asyncio.TimeoutError):
            raise TimeoutError("identity link timed out") from None
        except BaseException as exc:
            if type(exc) is _SanitisedDriverError:
                raise
            raise _driver_error(exc) from None
    other_users, other_persons, entity_uuid = _validated_link_facts(result)
    if other_users or other_persons:
        raise RuntimeError(
            "identity conflict: "
            f"person already linked to {other_users} other user(s), "
            f"user already linked to {other_persons} other person(s); "
            "resolve manually, identity was not shared or multiplied"
        )
    _safe_log("info", "Identity linked in group %s", group_id)
    return {
        "linked": True,
        "user_id": user_id,
        "person_name": person_name,
        "group_id": group_id,
        "entity_uuid": entity_uuid,
    }
