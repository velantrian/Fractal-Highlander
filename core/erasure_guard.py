"""Variant B: scoped erasure containment for Graphiti-backed memory.

An erasure is a durable tombstone plus an *affected area* computed from lineage
(see core/erasure_scope.py). Readers restrict only objects that carry a mark of an
open erasure, plus the derived-kind objects whose lineage is unknown; groups whose
independence is shown by lineage stay fully available. Nothing here is global:
there is no whole-graph quarantine, no scan of unrelated nodes and no legacy
``deleted=true`` flag that restricts anything but the flagged object itself.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import unicodedata
from datetime import datetime, timezone
from uuid import uuid4

from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    is_mixed_script_identifier,
    strip_invisible_glyphs,
    word_tokens,
)


class ErasureFenceChanged(RuntimeError):
    """The operation belongs to an obsolete erasure revision."""


class GroupWriteRestricted(RuntimeError):
    """New model-assisted writes are paused in a group with unresolved derived objects."""


# The same node/property is locked first by erase and application finalization.
# Neo4j acquires a write lock before reading a property used in its own SET.
# This serializes application-owned commit decisions, not upstream Graphiti writes.
LOCK_ERASURE_CONTROL = """
    MERGE (gate:FractalErasureControl {key:'global'})
    SET gate.fence_serial=coalesce(gate.fence_serial,0)+1
    WITH gate
"""

OPEN_STATUSES = "['PENDING_SCOPE','SCOPED']"
OPEN_TOMBSTONE = "(t.status IS NULL OR t.status IN " + OPEN_STATUSES + ")"   # callers bind `t` themselves

# Candidate tokens in any script; the length floor is applied in
# token_hashes (5 chars, or 3 for dense CJK/Hangul/kana).
_TOKEN = re.compile(r"[^\W_][\w-]{2,}")
_CJK = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\uac00-\ud7a3\U00020000-\U0002a6df]")
# Han/kana runs have no spaces, so a whole run hashes only itself;
# overlapping 4-grams let a copy with a different frame still match.
_HAN_KANA_RUN = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0002a6df]{3,}")
# Grouped digit sequences (card/phone) and grouped IBANs: each group is
# under the token floor, the joined sequence is the distinctive secret
# and hashes exactly like its ungrouped spelling.
_DIGIT_GROUPS = re.compile(r"\d{3,}(?:[ -]\d{3,})+")
_IBAN_GROUPS = re.compile(r"\b[a-z]{2}\d{2}(?: [a-z0-9]{4}){2,}(?: [a-z0-9]{1,3})?\b")
# Letter variants writers interchange, folded for token hashing only:
# Arabic wasla alef / alef maksura / teh marbuta and Persian yeh/keheh
# to their Arabic spellings, Hebrew final letters to regular ones.
_TOKEN_LETTER_FOLDS = {
    "\u0671": "\u0627", "\u0649": "\u064a", "\u0629": "\u0647",
    "\u06cc": "\u064a", "\u06a9": "\u0643",
    "\u05da": "\u05db", "\u05dd": "\u05de", "\u05df": "\u05e0",
    "\u05e3": "\u05e4", "\u05e5": "\u05e6",
}


_ALIAS = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verbatim with its secret (2026-12-17 probe: alias, token text,
    # candidate item/fields, group expr, event mode, candidates).
    # Sync pure classification, no await point: a forged
    # BaseException is just "not that type", an honest refusal.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _plain_str(value) -> str | None:
    """Plain stored text, or None for non-str/hostile/stateful values.

    Classify-and-rebuild in one step: a stateful __class__ that
    answers str once and int next used to crash _plain with a raw
    TypeError past every caller's documented refusal.
    """
    if not _isinstance_safe(value, str):
        return None
    try:
        return str.__getitem__(value, slice(None))
    except TypeError:
        return None


def _plain_datetime(value) -> datetime | None:
    """Plain rebuild of a datetime, or None if classification lied."""
    if not _isinstance_safe(value, datetime):
        return None
    try:
        field = lambda name: getattr(datetime, name).__get__(value)  # noqa: E731
        return datetime(field("year"), field("month"), field("day"), field("hour"),
                        field("minute"), field("second"), field("microsecond"),
                        tzinfo=field("tzinfo"), fold=field("fold"))
    except TypeError:
        return None


def _plain(value: str) -> str:
    """Stored characters of a str, ignoring subclass strip/len/iter/format lies.

    A str subclass whose strip() returned "victim-uuid" used to erase that
    victim, and one whose __format__ returned Cypher injected it through the
    f-string alias interpolations below. Slicing through the base class reads
    what is actually stored; honest subclasses keep working.
    """
    try:
        return str.__getitem__(value, slice(None))
    except TypeError:
        raise ValueError("invalid string value") from None


def _plain_seq(value) -> list | None:
    """Owned plain list of a list/tuple, or None; subclass __len__/__iter__
    lies (an endless candidate list hung admission) never reach a loop."""
    try:
        if _isinstance_safe(value, list):
            return list.__getitem__(value, slice(None))
        if _isinstance_safe(value, tuple):
            return list(tuple.__getitem__(value, slice(None)))
    except TypeError:
        return None
    return None


def _row_get(row, key: str):
    """Field of a driver row; a dict subclass get() must not forge fields."""
    try:
        if _isinstance_safe(row, dict):
            return dict.get(row, key)
        getter = getattr(row, "get", None)
    except BaseException:  # noqa: BLE001 - hostile __class__/get property
        raise RuntimeError("invalid observation row") from None
    if getter is None:
        raise RuntimeError("invalid observation row")
    try:
        return getter(key)
    except BaseException:  # noqa: BLE001 - sync surface, no await point:
        # a row.get raising KeyboardInterrupt/SystemExit/custom
        # BaseException escaped verbatim with its secret message
        # (2026-12-17 probe), past every caller's except Exception.
        raise RuntimeError("invalid observation row") from None


def _check_alias(alias: str) -> str:
    # Aliases are interpolated into Cypher; only plain identifiers may pass,
    # anything else is a caller bug that must fail closed, not inject.
    alias = _plain_str(alias)
    if alias is None:
        raise ValueError("invalid cypher alias")
    if not _ALIAS.match(alias):
        raise ValueError("invalid cypher alias")
    return alias


_MAX_ID_CHARS = 512
# Blank-rendering glyphs (same policy as erasure_dry_run._inert_id):
# "personal" + U+2800 renders as the real group while partitioning
# separately, so erasing the twin would report success on nothing real.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing inside an id, so category
# filters miss them and mixed-script detection only caught them
# incidentally: "personal" + U+180B is the same parallel
# partition as the blank glyphs above (same set as
# erasure_dry_run). Refused explicitly here.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mc viramas/musical stems render as nothing after a Latin base yet are
# spacing marks, so category filters miss them (same set as
# erasure_dry_run/erasure_scope): "personal" + U+A9C0 minted a parallel
# group here while scope refused it, so the erasure attested success on
# a twin the real area never touched.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible_base(value: str) -> bool:
    # Punctuation/currency alone ("...", "$") is not an identity a reader
    # can inspect; letters, numbers and symbols like ☀/🧠 are. Blank
    # glyphs and viramas are excluded despite their Lo/Mc category.
    return any(
        ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        and unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                         "Nd", "Nl", "No", "So")
        for ch in value)
_MAX_REVISION = 10 ** 12  # a 10**5000 revision crashed str/json downstream and the driver


def _valid_revision(value) -> bool:
    return type(value) is int and 0 <= value <= _MAX_REVISION


def _clean_id(value, field: str) -> str:
    """Exact identity for erasure operations: no padding, invisibles or surrogates.

    A padded/bidi uuid used to be passed verbatim to the driver, so the erase
    silently matched nothing (or a look-alike) while reporting by requested mode.
    """
    plain = _plain_str(value)
    if plain is None:
        raise ValueError(f"{field} must be a string")
    cleaned = str.strip(plain)
    if not cleaned or len(cleaned) > _MAX_ID_CHARS:
        raise ValueError(f"{field} is required and must be at most {_MAX_ID_CHARS} characters")
    if plain != cleaned:
        # Stripping used to retarget the operation: " victim\n" erased
        # victim, and a padded event_id was attested as its stripped twin.
        # Identity is exact or refused, as candidate_key already required.
        raise ValueError(f"{field} must not have surrounding whitespace")
    if any(ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
           or unicodedata.category(ch) in {"Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp", "Me"}
           for ch in cleaned):
        raise ValueError(f"{field} must not contain control or invisible characters")
    if not _has_visible_base(cleaned):
        # An invisible/combining/punctuation/currency-only id names
        # nothing visible; erasing it would attest success on an object
        # nobody can identify.
        raise ValueError(f"{field} must contain a visible letter, number or symbol")
    if any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
           or ch in IDENTIFIER_COLON_LOOKALIKES
           or ch in MODEL_SEPARATOR_BOX_LOOKALIKES for ch in cleaned):
        # Path/bracket/box separator twins ("personal【x】", "personal⁄x",
        # "personal│x") mint a parallel partition erasure_dry_run calls
        # inert, so erasing the twin attested success on nothing real.
        # Same canonical registries as identity/instance/dry_run.
        raise ValueError(f"{field} must not contain path, bracket or box separators")
    if any(ch != " " and unicodedata.category(ch) == "Zs" for ch in cleaned):
        raise ValueError(f"{field} must not contain non-ASCII spaces")
    if any("\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef" for ch in cleaned):
        raise ValueError(f"{field} must not contain variation selectors")
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        # NFD twins and compatibility look-alikes are a second identity
        # for the same visible name; only the canonical form may act.
        raise ValueError(f"{field} must be in canonical (NFKC) form")
    letters = [ch for ch in cleaned if ch.isalpha()]
    if any(ch.isascii() for ch in letters) and any(not ch.isascii() for ch in letters):
        # Mixed-script homoglyphs (Latin a + Cyrillic а) mint look-alike
        # identities; pure Cyrillic or pure Latin ids stay valid.
        raise ValueError(f"{field} must not mix ASCII and non-ASCII letters")
    if is_mixed_script_identifier(cleaned):
        # Same policy as erasure_scope/erasure_dry_run: combining-mark
        # twins ("personal" + U+20D0) and cross-script homoglyphs the
        # ASCII check above cannot see are a second identity here too.
        raise ValueError(f"{field} must not mix scripts or combining twins")
    return cleaned


# Visual-twin identity (same registries as Observer/access_gate/
# config/gateway, probed 2026-12-16): exact keys let candidates
# "l1"/"I1", "O0"/"00", "ace"/all-Cyrillic "асе", "log1"/"logl" both
# admit as two sources, and twin uuids both enter the previous-
# episode window (one episode double-counted). Upper twins fold
# before casefold so В/B, Н/H, Т/T, Η/H, Μ/M, Ν/N, Ζ/Z survive.
# S/5, Z/2, B/8, rn/m, cl/d stay distinct; stored ids stay verbatim
# and matching stays exact -- a twin is only refused/conflicted
# beside its twin in one set, never folded into the other's place.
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
    return unicodedata.normalize("NFKC", value.translate(_IDENTITY_SKELETON_UPPER)) \
        .translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _records_of(result) -> list | None:
    # Hostile records property / __class__ raised BaseException with a
    # secret verbatim (2026-12-17 probe); unreadable records attest
    # nothing, so callers' None arm refuses cleanly.
    try:
        return _plain_seq(getattr(result, "records", None))
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        return None


def _records(result, what: str) -> list:
    records = _records_of(result)
    if records is None or len(records) > 10_000:
        raise RuntimeError(f"{what} unavailable or ambiguous")
    return records


def _single_row(result, what: str):
    records = _records_of(result)
    if records is None or len(records) != 1:
        raise RuntimeError(f"{what} unavailable or ambiguous")
    _row_get(records[0], "__probe__")  # dict in tests, neo4j Record live
    return records[0]


_MAX_TOKEN_SCAN_CHARS = 2_000_000


def _fold_token_variants(text: str) -> list[str]:
    """Search-folded spellings of a text for token hashing.

    The old [A-Za-z0-9 Cyrillic] tokeniser hashed nothing at all for a
    Greek/Hebrew/Arabic/Armenian/Georgian/Hindi/Thai/Korean/CJK secret,
    fragmented accented Latin (résumé, café, größte) under the length
    floor, and let an invisible glyph inside a token split it under the
    floor, so a derived copy carrying the erased text was never flagged.
    Folding is containment-only (a skeleton collision only holds more,
    and live-text hashes are subtracted by the caller): NFKC + casefold
    (ß->ss, ſ->s, fullwidth/ligatures plain), combining marks stripped
    (résumé->resume, münchen->munchen, ё->е, pointed Hebrew/Arabic ->
    plain, Devanagari/Thai -> consonant skeleton), non-ASCII decimal
    digits folded to ASCII. Invisibles are hashed both glued (inside a
    token: "zor<ZWSP>blax" is zorblax) and as a space (between words:
    "hello<blank>world" still yields hello/world). Plain Latin/Cyrillic
    tokens fold to themselves, so stored tombstone hashes still match.
    """
    if text.isascii():
        return [text.lower()] + _skeleton_token_variants(text)
    folded = unicodedata.normalize("NFKC", text).casefold()
    # Translate tables are built from the text's unique chars only, so a
    # 2M-char scan never pays a per-char Python loop.
    space_table = {}
    for ch in set(folded):
        if (ch in _BLANK_GLYPHS or ch in _FORMAT_MN or ch in _MC_VIRAMAS
                # Zl/Zp joined the central blank registry, so the
                # glued variant now joins across them; the spaced
                # variant must still split (hello<LS>world).
                or unicodedata.category(ch) in ("Cf", "Co", "Cs",
                                                "Zl", "Zp")):
            space_table[ord(ch)] = " "
    glued = strip_invisible_glyphs(folded)
    variants = [glued]
    if space_table:
        spaced = folded.translate(space_table)
        if spaced != glued:
            variants.append(spaced)
    out = []
    for variant in variants:
        decomposed = unicodedata.normalize("NFD", variant)
        table = {}
        mark_table = {}
        has_marks = False
        for ch in set(decomposed):
            if ch in _TOKEN_LETTER_FOLDS:
                table[ord(ch)] = _TOKEN_LETTER_FOLDS[ch]
                mark_table[ord(ch)] = _TOKEN_LETTER_FOLDS[ch]
            elif ch == "\u0640":  # Arabic tatweel: elongation, not a letter
                table[ord(ch)] = None
                mark_table[ord(ch)] = None
            elif unicodedata.category(ch).startswith("M"):
                table[ord(ch)] = None
                has_marks = True
            elif unicodedata.category(ch) == "Nd" and not ch.isascii():
                table[ord(ch)] = str(unicodedata.digit(ch))
                mark_table[ord(ch)] = str(unicodedata.digit(ch))
        skeleton = decomposed.translate(table) if table else decomposed
        out.append(unicodedata.normalize("NFC", skeleton))
        if has_marks:
            # Mark-preserving twin beside the skeleton: stripping
            # every M mark left Hindi/Bengali/Tamil words as a
            # 2-3 char consonant skeleton under the distinctive
            # floor, so token_hashes(भाषा/বাংলা/தமிழ்) was empty and
            # a derived copy carrying the erased word was never
            # flagged (probe 2026-12-16).  The skeleton variant is
            # unchanged, so stored tombstone hashes still match;
            # this only adds containment.
            kept = (decomposed.translate(mark_table)
                    if mark_table else decomposed)
            out.append(unicodedata.normalize("NFC", kept))
    return out + _skeleton_token_variants(text)


# Every identity-registry glyph triggers too: "sⲉcretword" /
# "passwօrd" / "Ꮪecretword" / "ӏogin" hashed nothing in common
# with the erased plain spelling while the identity skeleton
# already folded those glyphs (probed 2026-12-16); the same held
# for Georgian/Lisu/IPA and kin once the registry grew to the
# whole manual table. Derived from the registry, never re-typed,
# so a glyph added there triggers here automatically. Over-
# triggering only adds a containment variant beside the plain
# hashes, never instead of them.
_SKELETON_TRIGGER = re.compile(
    "[аеорсхуѕіјһαορτυχικνεηАВЕКМНОРСТХЅІЈΑΒΕΗΙΚΜΝΟΡΤΧΖ01"
    + re.escape("".join(IDENTITY_RARE_GLYPH_SKELETON)) + "]")


def _skeleton_token_variants(text: str) -> list[str]:
    """Homoglyph-folded spellings beside the plain ones (containment).

    A derived copy respelling the erased word with a Cyrillic/Greek
    twin ("sеcretword", "ехposure") or same-script digits
    ("passw0rd", "10gin", "log1n") hashed nothing in common with the
    erased plain spelling, so containment never flagged it (probed
    2026-12-16). The folded variant is added beside the plain
    variants, never instead of them, so stored tombstone hashes
    still match; it is only built when an ASCII letter stands beside
    a twin glyph or 0/1, so plain Latin/Cyrillic text hashes exactly
    as before. Digits fold back to letters (0->o, 1->l and 1->i as
    two variants) because the plain side emits no digit form.
    """
    if not _SKELETON_TRIGGER.search(text) \
            or not re.search(r"[A-Za-z]", text):
        return []
    folded = strip_invisible_glyphs(
        unicodedata.normalize(
            "NFKC", text.translate(_IDENTITY_SKELETON_UPPER))
        .translate(_IDENTITY_SKELETON_UPPER).casefold()
        .translate(_IDENTITY_SKELETON))
    variants = [folded.translate(str.maketrans({"0": "o", "1": "l"}))]
    if "1" in folded:
        variants.append(
            folded.translate(str.maketrans({"0": "o", "1": "i"})))
    return variants


def _distinctive(token: str) -> bool:
    if len(token) >= 5:
        return True
    if len(token) >= 3 and _CJK.search(token) is not None:
        return True
    # A 4-codepoint mark word (भाषा) is two syllables, as
    # distinctive as a 5-letter plain token; its skeleton is 2.
    return len(token) == 4 and any(
        unicodedata.category(c).startswith("M") for c in token)


def token_hashes(text: str, cap: int = 600) -> list[str]:
    """Hashed distinctive-candidate tokens of a text (the erased text itself is not retained).

    The scan is bounded: an unbounded stored text made erasure (and every
    scope check) pay seconds of regex per call. Tokens past the bound are
    not hashed; episode bodies are far below it in practice.
    """
    if type(cap) is not int or not 0 <= cap <= 1_000_000:
        raise ValueError("cap must be an int between 0 and 1000000")
    plain_text = _plain_str(text)
    text = (plain_text or "")[:_MAX_TOKEN_SCAN_CHARS]
    found: set[str] = set()
    for variant in _fold_token_variants(text):
        for token in word_tokens(variant, extra_continuation="-_"):
            if _distinctive(token):
                found.add(token)
            found.update(part for part in re.split(r"[-_]", token)
                         if _distinctive(part))
            for run in _HAN_KANA_RUN.findall(token):
                if len(run) == 3:
                    found.add(run)
                else:
                    found.update(run[i:i + 4] for i in range(len(run) - 3))
        for groups in _DIGIT_GROUPS.findall(variant):
            joined = re.sub(r"[ -]", "", groups)
            if len(joined) >= 9:
                found.add(joined)
        for groups in _IBAN_GROUPS.findall(variant):
            joined = groups.replace(" ", "")
            if len(joined) >= 15:
                found.add(joined)
    return sorted(hashlib.sha256(t.encode()).hexdigest()[:16] for t in found)[:cap]


# --- reader predicates (object level; no scans of unrelated nodes) -----------------------
def _sub(template: str, alias: str) -> str:
    return template.replace("@N", _check_alias(alias))


_DERIVED_KIND = """(@N:Episodic AND (
    coalesce(@N.episode_kind,'') IN ['chat_turn','chat_summary'] OR coalesce(@N.name,'') IN ['chat_turn','chat_summary']
    OR coalesce(@N.source_description,'') = 'chat'
    OR coalesce(@N.source_description,'') STARTS WITH 'l3_profile:'))"""

_UNKNOWN_LINEAGE = """(""" + _DERIVED_KIND + """
    AND NOT coalesce(@N.chat_finalized,false) AND NOT coalesce(@N.lineage_reviewed,false)
    AND size(coalesce(@N.derived_source_ids,[])) = 0 AND size(coalesce(@N.recall_source_ids,[])) = 0
    AND size(coalesce(@N.summarized_turns,[])) = 0)"""

_ORIGINAL = """(@N:Episodic AND coalesce(@N.origin_class,'') IN ['owner','untrusted','system']
    AND coalesce(@N.recall_derived,false) = false
    AND size(coalesce(@N.derived_source_ids,[])) = 0 AND size(coalesce(@N.recall_source_ids,[])) = 0
    AND size(coalesce(@N.summarized_turns,[])) = 0 AND @N.provenance_id IS NULL
    AND NOT (""" + _DERIVED_KIND + """))"""

# A tombstone whose area is not (yet) computed: being scoped, or created without a lineage seed.
# Fail closed for its own group's derived objects only.
# (variable names inside EXISTS must not collide with the caller's, e.g. edge endpoints `t`)
_UNSCOPED = "(fz_t.status IS NULL OR fz_t.status = 'PENDING_SCOPE')"
_PENDING_GROUP = "EXISTS { MATCH (fz_t:FractalErasure {group_id:@N.group_id}) WHERE " + _UNSCOPED + " }"
_PENDING_ANY = "EXISTS { MATCH (fz_t:FractalErasure) WHERE " + _UNSCOPED + " }"
_ANY_TOMBSTONE = "EXISTS { MATCH (:FractalErasure) }"


def blocked_node(alias: str, *, source_claim: bool = False) -> str:
    """True when readers must not return this node.

    Object level: the object is deleted, tombstoned, individually quarantined, or carries a
    mark of an open erasure. While an erasure is still being scoped (a short, crash-safe
    window) derived objects of its group, and derived-kind episodes anywhere, are held.
    Derived-kind episodes (chat/L3) with unknown lineage are held once any tombstone exists.
    """
    return _sub("""(
        coalesce(@N.deleted,false) = true
        OR coalesce(@N.erasure_quarantined,false) = true
        OR size(coalesce(@N.erasure_quarantine,[])) > 0
        OR EXISTS { MATCH (:FractalErasure {target_uuid:@N.uuid}) }
        OR (NOT @N:Episodic AND """ + _PENDING_GROUP + """)
        OR (@N:Episodic AND NOT """ + _ORIGINAL + """ AND """ + _PENDING_GROUP + """)
        OR (NOT @N:Episodic AND """ + _UNSETTLED_GROUP + """)
        OR (@N:Episodic AND NOT """ + _ORIGINAL + """ AND """ + _UNSETTLED_GROUP + """)
        OR ((NOT @N:Episodic OR NOT """ + _ORIGINAL + """) AND """
              + recall_group_hold("@N.group_id", source_claim=source_claim) + """)
        OR (""" + _DERIVED_KIND + """ AND """ + _PENDING_ANY + """)
        OR (""" + _UNKNOWN_LINEAGE + """ AND """ + _ANY_TOMBSTONE + """)
    )""", alias)


def unknown_lineage(alias: str) -> str:
    """Derived-kind episode (chat/summary/L3) whose lineage was never recorded."""
    return _sub(_UNKNOWN_LINEAGE, alias)


def visible_node(alias: str, *, source_claim: bool = False) -> str:
    return "NOT " + blocked_node(alias, source_claim=source_claim)


def visible_edge(rel: str, start: str, end: str) -> str:
    rel = _check_alias(rel)  # plain before the f-string below interpolates it
    own = _sub("""(coalesce(@N.deleted,false) = false
        AND size(coalesce(@N.erasure_quarantine,[])) = 0
        AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:@N.uuid}) }
        AND NOT """ + _PENDING_GROUP + ")", rel)
    return (own + " AND NOT " + recall_group_hold(f"{rel}.group_id")
            + " AND " + visible_node(start) + " AND " + visible_node(end))


# --- state ----------------------------------------------------------------------------

# Every driver query in this module goes through _execute: the raw
# execute_query sites were unbounded (2026-12-16 probe) -- a hanging
# driver hung the erasure fence forever, a driver-raised TimeoutError
# leaked its bolt URI with credentials and masqueraded as budget
# expiry, and a self-cancelling driver masqueraded as the caller
# being cancelled. 180s matches the other driver boundaries. A timed
# -out mutation is "unknown, reconcile" (the tombstone/event identity
# is idempotent per target UUID), never "did not happen".
_DRIVER_TIMEOUT_S = 180.0
_SAFE_DRIVER_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_.]{0,127}\Z")


async def _execute(graphiti, query: str, **params):
    """One bounded driver query; failure attests nothing, leaks nothing.

    The driver's plain error ``code`` (e.g. Neo.ClientError...) is the
    one field _create_schema legitimately needs, so a code shaped
    like a code is carried over; the message, which can carry the
    bolt URI and credentials, never is.
    """
    # Sync surface first, separately (2026-12-17 probe): evaluating
    # the driver call inside the await's try let a
    # hostile driver/execute_query property or sync raise escape
    # verbatim -- KeyboardInterrupt/SystemExit/custom BaseException
    # with the bolt secret, sync CancelledError masquerading as outer
    # cancellation, sync TimeoutError as budget expiry. bounded_await
    # only converts what the awaitable itself raises.
    try:
        probe = graphiti.driver.execute_query(query, **params)
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        raise RuntimeError("erasure driver query failed") from None
    try:
        return await bounded_await(probe, _DRIVER_TIMEOUT_S)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        raise RuntimeError("erasure driver query timed out") from None
    except Exception as exc:
        err = RuntimeError("erasure driver query failed")
        try:
            code = getattr(exc, "code", None)
        except BaseException:  # noqa: BLE001 - hostile code property
            code = None
        plain_code = _plain_str(code)
        if plain_code is not None and _SAFE_DRIVER_CODE.match(plain_code):
            err.code = plain_code
        raise err from None


async def _create_schema(graphiti, statement: str) -> None:
    """``IF NOT EXISTS`` is not race-free: two connections creating the same schema rule at the
    same moment make the loser fail with ...SchemaRuleAlreadyExists. That outcome is the one we
    wanted, so it is not an error; anything else is raised."""
    try:
        await _execute(graphiti, statement)
    except Exception as exc:  # noqa: BLE001 - narrowed by the server code below
        # Only the driver's plain error code attests "already exists": a
        # lying __str__ containing AlreadyExists used to swallow a real
        # Forbidden, leaving the erasure constraints silently uncreated.
        try:
            code = getattr(exc, "code", None)
        except BaseException:  # noqa: BLE001 - hostile code property
            code = None
        plain_code = _plain_str(code)
        if plain_code is None or "AlreadyExists" not in plain_code:
            raise


async def ensure_erasure_constraints(graphiti) -> None:
    await _create_schema(graphiti,
        "CREATE CONSTRAINT fractal_erasure_target_unique IF NOT EXISTS "
        "FOR (t:FractalErasure) REQUIRE t.target_uuid IS UNIQUE")
    await _create_schema(graphiti,
        "CREATE CONSTRAINT fractal_erasure_control_unique IF NOT EXISTS "
        "FOR (c:FractalErasureControl) REQUIRE c.key IS UNIQUE")
    await _create_schema(graphiti,
        "CREATE INDEX fractal_erasure_status IF NOT EXISTS FOR (t:FractalErasure) ON (t.status)")


async def read_erasure_state(graphiti) -> tuple[int, bool]:
    """(revision, any open erasure). A fresh observation of two tiny labels; no node scan."""
    result = await _execute(graphiti,
        "OPTIONAL MATCH (c:FractalErasureControl {key:'global'}) "
        "WITH coalesce(c.revision,0) AS revision "
        "RETURN revision, EXISTS { MATCH (t:FractalErasure) WHERE " + OPEN_TOMBSTONE + " } AS open"
    )
    row = _single_row(result, "erasure state")
    revision, is_open = _row_get(row, "revision"), _row_get(row, "open")
    if not _valid_revision(revision) or type(is_open) is not bool:
        raise RuntimeError("invalid erasure state")
    return revision, is_open


async def last_erasure_at(graphiti):
    """Time of the most recent erasure (None if there never was one)."""
    result = await _execute(graphiti, "OPTIONAL MATCH (t:FractalErasure) RETURN max(t.erased_at) AS at")
    records = _records_of(result)
    if records is None or len(records) > 1:
        raise RuntimeError("last erasure time unavailable or ambiguous")
    value = _row_get(records[0], "at") if records else None
    if value is None:
        return None
    plain_dt = _plain_datetime(value)
    if plain_dt is not None:
        # Plain rebuild from base-class descriptors: a datetime subclass
        # isoformat()/year forged 1999 for a stored 2026 moment, and
        # callers compare/log what we return.
        return plain_dt
    plain_value = _plain_str(value)
    if plain_value is None:
        raise RuntimeError("invalid last erasure time")
    # Central contract, canonical UTC: bare fromisoformat attested twin
    # spellings ("-00:00", "+00:60") and returned naive datetimes that
    # callers' .timestamp() read as local time, shifting the
    # export-predates-erasure gate by the local offset (2026-12-16).
    from core.datetime_utils import normalize_dt
    parsed = normalize_dt(plain_value)
    if parsed is None:
        raise RuntimeError("invalid last erasure time")
    return parsed


async def require_erasure_revision(graphiti, expected: int, group_id: str | None = None) -> None:
    """Fresh, fail-closed check before provider work or exposing an operation result.

    With ``group_id`` only erasures in that group invalidate the operation (document ingest
    reads only that group); without it any erasure does (chat reads every group).
    """
    if not _valid_revision(expected):
        raise ValueError("invalid expected erasure revision")
    if group_id is None:
        revision, _ = await read_erasure_state(graphiti)
        if revision != expected:
            raise ErasureFenceChanged("erasure revision changed; start a new authorized operation")
        return
    group_id = _clean_id(group_id, "group_id")
    result = await _execute(graphiti,
        "OPTIONAL MATCH (t:FractalErasure {group_id:$g}) WHERE t.revision > $r RETURN count(t) AS n",
        g=group_id, r=expected)
    n = _row_get(_single_row(result, "erasure revision"), "n")
    if not _valid_revision(n):
        raise RuntimeError("invalid erasure revision observation")
    if n > 0:
        raise ErasureFenceChanged("an erasure in this group happened meanwhile; start a new authorized operation")


async def require_erasure_state(graphiti, expected: tuple[int, bool]) -> None:
    """Fence on the erasure revision. The second element is informational (open erasures
    can resolve without any deletion) and does not invalidate an operation."""
    expected = _plain_seq(expected)
    if (expected is None or len(expected) != 2
            or not _valid_revision(expected[0])
            or type(expected[1]) is not bool):
        raise ValueError("invalid expected erasure state")
    revision, _ = await read_erasure_state(graphiti)
    if revision != expected[0]:
        raise ErasureFenceChanged("erasure revision changed; discard stale operation")


# A write that reached Graphiti (durable write-attempt marker) and whose outcome was never settled,
# while an erasure newer than the write's snapshot exists: which objects it created is unknown, so
# nothing can be marked and the group cannot be declared safe. Derived from durable records, so it
# holds after a process restart without any in-memory state.
_UNSETTLED_INGEST_T = """{c}.state IN ['PENDING','RECONCILIATION_REQUIRED'] AND {c}.write_attempted_at IS NOT NULL
        AND {c}.late_settled_at IS NULL"""
UNSETTLED_INGEST = _UNSETTLED_INGEST_T.format(c="c")
UNSETTLED_CHAT = "a.state = 'OPEN'"


def active_recall_claim(alias: str = "c") -> str:
    """A receipt-bearing attempt that may have reached Graphiti but is not confirmed or settled."""
    alias = _check_alias(alias)
    return _UNSETTLED_INGEST_T.format(c=alias) + f" AND {alias}.recall_receipt_id IS NOT NULL"


_GROUP_EXPR = re.compile(r"(\$[A-Za-z_][A-Za-z0-9_]{0,63}|@N\.group_id|[A-Za-z_][A-Za-z0-9_]{0,63}\.group_id)\Z")


def recall_group_hold(group_expr: str, *, source_claim: bool = False) -> str:
    # Only the writer's atomic source validation may exclude its own claim.
    # All public readers and all other writers see the durable hold.
    # group_expr is interpolated into Cypher: only a parameter or an
    # alias.group_id (or the @N placeholder) may pass, never raw text.
    if type(source_claim) is not bool:
        # source_claim="false" used to enable excluding one's own claim
        # from the recall hold by truthiness, like hard="false" before it.
        raise ValueError("source_claim must be a bool")
    plain_expr = _plain_str(group_expr)
    if plain_expr is None or not _GROUP_EXPR.match(plain_expr):
        raise ValueError("invalid group expression")
    group_expr = plain_expr
    exclude = (" AND ($source_claim_token IS NULL OR fz_rc.token <> $source_claim_token)"
               if source_claim else "")
    return ("EXISTS { MATCH (fz_rc:FractalIngestClaim) WHERE fz_rc.group_id = " + group_expr
            + " AND " + active_recall_claim("fz_rc") + exclude + " }")


def ingest_erasure_relation(claim: str = "c", tomb: str = "t") -> str:
    """Cypher: RELATED, UNRELATED or UNKNOWN, from durable selected sources and event scope.

    Same-group extraction retains its existing revision fence. For a receipt from another
    group, a newer revision alone is not evidence of dependence. The event's pre-purge
    footprint includes transitive episode -> entity -> episode lineage. Pending scope or
    legacy/incomplete metadata cannot prove independence. Never use mutable blocked_groups
    as evidence: recovery itself writes that property.
    """
    c, t = _check_alias(claim), _check_alias(tomb)
    return f"""(CASE
        WHEN {t}.revision IS NULL THEN
            CASE WHEN {c}.recall_receipt_id IS NULL THEN 'UNRELATED' ELSE 'UNKNOWN' END
        WHEN {c}.group_id = {t}.group_id AND
             coalesce({c}.erasure_revision,0) < {t}.revision THEN 'RELATED'
        WHEN {c}.recall_receipt_id IS NULL THEN 'UNRELATED'
        WHEN {c}.recall_receipt_revision IS NOT NULL AND
             {t}.revision <= {c}.recall_receipt_revision THEN 'UNRELATED'
        WHEN any(fz_sid IN coalesce({c}.recall_source_ids,[]) WHERE
                 fz_sid = {t}.target_uuid OR fz_sid IN coalesce({t}.seed_entities,[])
                 OR fz_sid IN coalesce({t}.seed_edges,[])
                 OR fz_sid IN coalesce({t}.scope_affected_ids,[])) THEN 'RELATED'
        WHEN {t}.revision > coalesce({c}.erasure_revision,0) AND
             {c}.group_id IN coalesce({t}.scope_affected_groups,[]) THEN 'RELATED'
        WHEN coalesce({c}.recall_scope_version,0) <> 1
             OR {c}.recall_receipt_revision IS NULL
             OR size(coalesce({c}.recall_source_ids,[])) = 0
             OR {t}.status IS NULL OR {t}.status = 'PENDING_SCOPE'
             OR coalesce({t}.scope_relation_version,0) <> 1
             OR {t}.scope_affected_ids IS NULL OR {t}.scope_affected_groups IS NULL
             THEN 'UNKNOWN'
        ELSE 'UNRELATED' END)"""


def ingest_crosses_erasure(claim: str = "c", tomb: str = "t") -> str:
    """Unknown relation keeps the hold; only proven relation permits exposure marks."""
    return f"({ingest_erasure_relation(claim, tomb)} <> 'UNRELATED')"

# Read side of the same fact (variable names unique: callers bind s/t/r/n/m/e/c/a). While such an attempt
# exists in a node's group, the group's DERIVED objects (entities, edges, communities, non-original episodes)
# are held from every reader: the unknown write may have stored text of an erased object in any of them,
# and nothing can be marked because it is unknown which.
_UNSETTLED_GROUP = ("EXISTS { MATCH (fz_c:FractalIngestClaim|FractalChatWriteAttempt {group_id:@N.group_id}) "
                    "WHERE fz_c.state IN ['OPEN','PENDING','RECONCILIATION_REQUIRED'] AND fz_c.late_settled_at IS NULL "
                    "AND (fz_c:FractalChatWriteAttempt OR fz_c.write_attempted_at IS NOT NULL) "
                    "AND EXISTS { MATCH (fz_u:FractalErasure) WHERE "
                    "((fz_c:FractalChatWriteAttempt AND fz_u.revision > coalesce(fz_c.erasure_revision,0)) OR "
                    "(fz_c:FractalIngestClaim AND " + ingest_crosses_erasure("fz_c", "fz_u") + ")) } }")


async def require_group_writable(graphiti, group_id: str) -> None:
    """Pause model-assisted writes only in groups with unresolved Graphiti-derived objects.

    Those objects would be fed back to the model as candidates by add_episode; hiding
    them at read time does not help. Other groups are unaffected.
    """
    group_id = _clean_id(group_id, "group_id")
    result = await _execute(graphiti,
        "OPTIONAL MATCH (t:FractalErasure) WHERE " + OPEN_TOMBSTONE
        + " AND $g IN coalesce(t.blocked_groups, [t.group_id]) WITH count(t) AS n RETURN n, "
        + "EXISTS { MATCH (c:FractalIngestClaim {group_id:$g}) WHERE " + UNSETTLED_INGEST
        + " AND EXISTS { MATCH (u:FractalErasure) WHERE " + ingest_crosses_erasure("c", "u") + " } }"
        + " AS ingest_unsettled, "
        + "EXISTS { MATCH (a:FractalChatWriteAttempt {group_id:$g}) WHERE " + UNSETTLED_CHAT
        + " AND EXISTS { MATCH (u:FractalErasure) WHERE u.revision > coalesce(a.erasure_revision,0) } }"
        + " AS chat_unsettled, " + recall_group_hold("$g") + " AS recall_unsettled",
        g=group_id,
    )
    row = _single_row(result, "write restriction state")
    n = _row_get(row, "n")
    flags = {k: _row_get(row, k)
             for k in ("recall_unsettled", "ingest_unsettled", "chat_unsettled")}
    if (not _valid_revision(n)
            or any(type(v) is not bool for v in flags.values())):
        raise RuntimeError("invalid write restriction state")
    if flags["recall_unsettled"]:
        raise GroupWriteRestricted(
            f"group {group_id!r}: a receipt-derived write is not yet confirmed or reconciled")
    if flags["ingest_unsettled"] or flags["chat_unsettled"]:
        raise GroupWriteRestricted(
            f"group {group_id!r}: a write whose outcome is unknown crossed an erasure; it must be settled "
            "(core.settlement.settle_unsettled_write) before model-assisted writes resume")
    if n > 0:
        raise GroupWriteRestricted(
            f"group {group_id!r} has derived objects of an erasure that are not yet rebuilt or cleared")


async def live_previous_episode_uuids(graphiti, group_id: str, reference_time, limit: int = 10) -> list[str] | None:
    """The previous-episode window for add_episode without erased/quarantined episodes.

    Graphiti's default window ignores Fractal's deletion state. Returns None (use Graphiti's
    default) when the group has no tombstone, so unaffected groups behave exactly as before.
    """
    group_id = _clean_id(group_id, "group_id")
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("limit must be an int between 1 and 1000")
    plain_ref_dt = _plain_datetime(reference_time)
    plain_ref_str = _plain_str(reference_time)
    if plain_ref_dt is not None:
        reference_time = plain_ref_dt
    elif plain_ref_str is not None:
        # Central contract, canonicalised before the driver: a twin
        # spelling ("-00:00", "+00:60", week without weekday) used to
        # pass bare-fromisoformat validation and reach the driver
        # verbatim, where its comparison attested a different moment
        # than the one validated (2026-12-16).
        from core.datetime_utils import normalize_dt
        reference_time = normalize_dt(plain_ref_str)
        if reference_time is None:
            raise ValueError("reference_time must be an ISO datetime")
    elif reference_time is not None:
        raise ValueError("reference_time must be a datetime, ISO string or None")
    has = await _execute(graphiti,
        "OPTIONAL MATCH (t:FractalErasure {group_id:$g}) WITH count(t) AS n "
        "RETURN n + CASE WHEN EXISTS { MATCH (e:Episodic {group_id:$g}) "
        "WHERE coalesce(e.deleted,false) OR coalesce(e.erasure_quarantined,false) "
        "OR size(coalesce(e.erasure_quarantine,[])) > 0 } THEN 1 ELSE 0 END AS n", g=group_id)
    n = _row_get(_single_row(has, "previous episode state"), "n")
    if not _valid_revision(n):
        raise RuntimeError("invalid previous episode state")
    if n == 0:
        return None
    rows = await _execute(graphiti,
        """
        MATCH (e:Episodic {group_id:$g})
        WHERE e.valid_at <= $ref AND """ + visible_node("e") + """
        RETURN e.uuid AS uuid ORDER BY e.valid_at DESC, e.uuid DESC LIMIT $limit
        """,
        g=group_id, ref=reference_time, limit=limit,
    )
    records = _records_of(rows)
    if records is None or len(records) > limit:
        raise RuntimeError("invalid previous episode window")
    uuids = []
    seen_keys = set()
    for record in records:
        try:
            uuid = _clean_id(_row_get(record, "uuid"), "episode uuid")
        except ValueError:
            raise RuntimeError("invalid previous episode window") from None
        if _identity_key(uuid) in seen_keys:
            # A duplicated episode identity in the window is ambiguous:
            # feeding it twice to add_episode double-counts one episode.
            # Visual twins ("l1"/"I1", "ace"/"асе") are the same
            # ambiguity under exact keys (probed 2026-12-16).
            raise RuntimeError("invalid previous episode window")
        seen_keys.add(_identity_key(uuid))
        uuids.append(uuid)
    return list(reversed(uuids))


async def _content_hashes(graphiti, uuid: str) -> list[str]:
    result = await _execute(graphiti,
        "MATCH (n:Episodic {uuid:$u}) RETURN coalesce(n.content, n.episode_body, '') AS c", u=uuid)
    records = _records_of(result)
    if records is None or len(records) > 1:
        raise RuntimeError("invalid erasure content observation")
    if not records:
        return []
    content = _plain_str(_row_get(records[0], "c"))
    if content is None:
        # Unknown erased text must not hash to "nothing to contain".
        raise RuntimeError("invalid erasure content observation")
    return token_hashes(content)


_NEW_EVENT = LOCK_ERASURE_CONTROL + """
        MATCH (n {uuid:$uuid})
        WITH gate,collect(n) AS targets
        WHERE size(targets)=1
        WITH gate,targets[0] AS n
        WHERE NOT (coalesce(n.deleted,false)=true
                   AND EXISTS { MATCH (:FractalErasure {target_uuid:$uuid}) })
        OPTIONAL MATCH (n)-[:MENTIONS]->(m:Entity)
        WITH gate,n,collect(DISTINCT m.uuid) AS mentioned
        OPTIONAL MATCH ()-[r:RELATES_TO]->()
          WHERE r.group_id = n.group_id
            AND (n.uuid IN coalesce(r.episodes,[]) OR r.uuid IN coalesce(n.entity_edges,[]))
        WITH gate,n,mentioned,collect(DISTINCT r.uuid) AS edges
        MERGE (t:FractalErasure {target_uuid:$uuid})
        ON CREATE SET t.event_id=$event_id, t.created_at=$ts, t.group_id=n.group_id, t.mode=$mode,
            t.status='PENDING_SCOPE', t.target_label=head(labels(n)), t.valid_at=toString(n.valid_at),
            t.seed_entities=mentioned, t.seed_edges=edges, t.token_hashes=$hashes,
            t.blocked_groups=[n.group_id], t.erased_at=$ts, t.revision=coalesce(gate.revision,0)+1,
            gate.revision=coalesce(gate.revision,0)+1
        WITH n,gate,t,(t.event_id=$event_id) AS fresh
        OPTIONAL MATCH (run:TaskRun)-[]->(n)
        WITH n,gate,t,fresh,collect(DISTINCT run) AS runs
        FOREACH (run IN runs | SET run.erasure_quarantined=true)
        FOREACH (_ IN CASE WHEN $hard THEN [1] ELSE [] END | SET t.hard_deleted_at=coalesce(t.hard_deleted_at,$ts))
        FOREACH (_ IN CASE WHEN $hard THEN [] ELSE [1] END | SET n.deleted=true, n.deleted_at=coalesce(n.deleted_at,$ts))
        WITH n,gate,t,fresh,$hard AS hard
        WITH n,gate,t,fresh,hard,t.event_id AS event_id,t.revision AS event_revision,
             gate.revision AS database_revision,t.mode AS event_mode,t.status AS event_status
        FOREACH (_ IN CASE WHEN hard THEN [1] ELSE [] END | DETACH DELETE n)
        RETURN fresh,event_id,event_revision,database_revision,event_mode,event_status
        """

# Already erased (soft flag or physically gone): read the event, upgrade soft->hard when asked.
_KNOWN_EVENT = LOCK_ERASURE_CONTROL + """
        OPTIONAL MATCH (n {uuid:$uuid})
        WITH gate,collect(n) AS targets
        OPTIONAL MATCH (t:FractalErasure {target_uuid:$uuid})
        WITH gate,targets,t,($hard AND t IS NOT NULL AND size(targets)=1) AS upgrade
        FOREACH (_ IN CASE WHEN upgrade THEN [1] ELSE [] END |
                 SET t.hard_deleted_at=coalesce(t.hard_deleted_at,$ts))
        FOREACH (x IN CASE WHEN upgrade THEN targets ELSE [] END | DETACH DELETE x)
        RETURN t IS NOT NULL AS known, upgrade, size(targets) AS present, t.event_id AS event_id,
               t.revision AS event_revision, gate.revision AS database_revision,
               t.mode AS event_mode, t.status AS event_status
        """


_EVENT_STATUS = re.compile(r"[A-Z][A-Z_]{0,31}\Z")


def _event_fields(row) -> dict:
    """Validated identity/revision/mode/status of an erasure event row.

    A forged row (fresh="false", event_id with a newline, revision "x")
    used to be attested verbatim and even drove scope_erasure; the result
    of an erasure is evidence, so every field is checked before use.
    """
    event_id = _row_get(row, "event_id")
    if event_id is not None:
        try:
            event_id = _clean_id(event_id, "event_id")
        except ValueError:
            raise RuntimeError("invalid erasure event observation") from None
    event_revision = _row_get(row, "event_revision")
    database_revision = _row_get(row, "database_revision")
    if event_revision is not None and not _valid_revision(event_revision):
        raise RuntimeError("invalid erasure event observation")
    if not _valid_revision(database_revision):
        raise RuntimeError("invalid erasure event observation")
    event_mode = _row_get(row, "event_mode")
    if event_mode is not None:
        event_mode = _plain_str(event_mode)
        if event_mode not in ("soft", "hard"):
            raise RuntimeError("invalid erasure event observation")
    event_status = _row_get(row, "event_status")
    if event_status is not None:
        event_status = _plain_str(event_status)
        if event_status is None or not _EVENT_STATUS.match(event_status):
            raise RuntimeError("invalid erasure event observation")
    return {"event_id": event_id, "event_revision": event_revision,
            "database_revision": database_revision,
            "event_mode": event_mode, "event_status": event_status}


async def erase_node(graphiti, *, uuid: str, hard: bool = False) -> dict:
    """Caller enforces permission. Idempotent per target UUID.

    Phase 1 is one lock-serialized statement: the first request creates the event (tombstone with
    the lineage seed, event_id and event revision fixed ON CREATE, one database-revision bump) and
    performs the requested mode. Every later request - concurrent, after the area was rebuilt, after
    the node was physically deleted - finds that event and never rewrites its identity, seed or
    status. A hard request after a soft one deletes the node physically and records
    ``hard_deleted_at``; it does not reopen the event or bump any revision.
    Phase 2 (core.erasure_scope.scope_erasure) is run only by the creating request; if the process
    dies in between, the group stays held (PENDING_SCOPE) and scope_pending_erasures() finishes it.

    The result separates ``event_revision`` (database revision at which this event was created,
    fixed) from ``database_revision`` (current, global) and states ``performed_mode`` - what this
    call actually did: "soft", "hard" or "none" (``requested_mode`` is what was asked)."""
    uuid = _clean_id(uuid, "uuid")
    if type(hard) is not bool:
        # hard="false"/1/object() used to arm a physical delete by truthiness.
        raise ValueError("hard must be a bool")
    await ensure_erasure_constraints(graphiti)
    hashes = await _content_hashes(graphiti, uuid)
    mode = "hard" if hard else "soft"
    ts = datetime.now(timezone.utc).isoformat()
    out = {"found": False, "deleted": False, "requested_mode": mode, "performed_mode": "none",
           "mode": "none", "idempotent_repeat": False, "event_id": None, "event_revision": None,
           "erasure_revision": None, "database_revision": None, "event_mode": None,
           "event_status": None, "node_state": "absent", "area": None}
    event_id = str(uuid4())
    result = await _execute(graphiti,
        _NEW_EVENT, uuid=uuid, ts=ts, mode=mode, event_id=event_id, hashes=hashes, hard=hard)
    records = _records(result, "erasure event")
    if len(records) == 1:
        row = records[0]
        fresh = _row_get(row, "fresh")
        if type(fresh) is not bool:
            raise RuntimeError("invalid erasure event observation")
        fields = _event_fields(row)
        if fresh and fields["event_id"] is None:
            raise RuntimeError("invalid erasure event observation")
        out.update(found=True, deleted=True, performed_mode=mode, mode=mode,
                   idempotent_repeat=not fresh,
                   erasure_revision=fields["event_revision"],
                   node_state="absent" if hard else "soft", **fields)
        if fresh:
            from core.erasure_scope import scope_erasure
            area = await scope_erasure(graphiti, fields["event_id"])
            if not _isinstance_safe(area, dict):
                raise RuntimeError("invalid erasure scope observation")
            out["area"] = area
            status = _plain_str(dict.get(area, "status"))
            if status is not None and _EVENT_STATUS.match(status):
                out["event_status"] = status
        return out
    result = await _execute(graphiti, _KNOWN_EVENT, uuid=uuid, ts=ts, hard=hard)
    records = _records(result, "erasure event")
    if len(records) != 1:
        return out
    row = records[0]
    known, upgrade, present = (_row_get(row, "known"), _row_get(row, "upgrade"),
                               _row_get(row, "present"))
    if type(known) is not bool or type(upgrade) is not bool \
            or not _valid_revision(present):
        raise RuntimeError("invalid erasure event observation")
    if not known:
        return out
    fields = _event_fields(row)
    performed = "hard" if upgrade else "none"
    out.update(found=True, deleted=True, performed_mode=performed, mode=performed,
               idempotent_repeat=True,
               erasure_revision=fields["event_revision"],
               node_state="absent" if (upgrade or not present) else "soft", **fields)
    return out


async def quarantine_unconfirmed_episode(graphiti, episode_uuid: str) -> None:
    """Monotonic isolation of an exact known upstream write; no auto-repair."""
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    await _execute(graphiti,
        "MATCH (e:Episodic {uuid:$uuid}) SET e.erasure_quarantined=true",
        uuid=episode_uuid,
    )


_CANDIDATE_KINDS = {"episode", "entity", "edge", "community"}
_INVALID_CANDIDATE = ("", "", "")


def candidate_key(item: dict) -> tuple[str, str, str]:
    """Clean identity, or a sentinel that admission never returns.

    Dirty identity (missing/unhashable/padded/invisible) used to crash search
    or mint a look-alike key; now it simply cannot be admitted.
    """
    if not _isinstance_safe(item, dict):
        return _INVALID_CANDIDATE
    # Base-class get and plain comparison: a dict/str subclass must not
    # forge the identity that admission then attests.
    raw_kind, raw_uuid, raw_group = (dict.get(item, "type"), dict.get(item, "uuid"),
                                     dict.get(item, "group_id"))
    try:
        kind = _clean_id(raw_kind, "type")
        uuid = _clean_id(raw_uuid, "uuid")
        group_id = _clean_id(raw_group, "group_id")
    except ValueError:
        return _INVALID_CANDIDATE
    if (kind not in _CANDIDATE_KINDS or _plain_str(raw_kind) != kind
            or _plain_str(raw_uuid) != uuid or _plain_str(raw_group) != group_id):
        return _INVALID_CANDIDATE
    return kind, uuid, group_id


def _utf8_encodable(value: str) -> bool:
    try:
        str.encode(value, "utf-8")
    except UnicodeEncodeError:
        return False  # lone surrogates crashed the driver encode raw
    return True


RAW_TEXT = "_raw_text"   # key under which search code carries the text exactly as Graphiti returned it


async def admit_search_candidates(graphiti, candidates: list[dict]) -> set[tuple[str, str, str]]:
    """Check durable identity, erasure state and freshness of text, after Graphiti search, before ranking.

    One batched statement; the order matters. First identity: exactly one VISIBLE object of that type, uuid and
    group must exist (two are ambiguous and rejected, whatever their text). Only then is the text compared. A candidate that carries ``_raw_text`` = [t1, t2] (the text Graphiti returned,
    BEFORE any truncation for display) is admitted only if the same fields in Neo4j are still exactly equal:
    episode content; entity name+summary; edge fact+name; community name+summary. If the text changed after the
    search, the candidate is excluded: its relevance score was computed for the old text and must not pass to a
    new one. Candidates without ``_raw_text`` are checked for identity and erasure state only.

    Provenance stamp: every candidate dict leaves with ``primary_source``
    overwritten by this gate (a caller-supplied value is never trusted).
    It is True only when lineage reaches a visible, same-group episode that
    is not chat-derived (episode: itself; entity: MENTIONS; edge:
    ``episodes``/``entity_edges``; community: HAS_MEMBER then MENTIONS).
    Derived objects extracted only from prior chat turns — or with no
    lineage at all — are continuity/navigation, never verifier evidence:
    otherwise an assistant reply would confirm itself through its own
    extraction. The contract is tool-agnostic; this Cypher is one adapter.
    """
    candidates = _plain_seq(candidates)
    if candidates is None:
        raise ValueError("candidates must be a list")
    if len(candidates) > 10_000:
        raise ValueError("too many candidates")
    if not candidates:
        return set()
    by_key: dict[tuple[str, str, str], list | None] = {}
    conflicted: set[tuple[str, str, str]] = set()
    skeleton_owner: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    items_by_key: dict[tuple[str, str, str], list[dict]] = {}
    raw_budget = 32_000_000  # aggregate freshness-proof text sent to the driver
    for item in candidates:
        if _isinstance_safe(item, dict):
            # Reset before any check: a forged stamp must not survive a
            # conflict, an exclusion, or an early return below.
            dict.__setitem__(item, "primary_source", False)
        key = candidate_key(item)
        if key == _INVALID_CANDIDATE:
            continue
        items_by_key.setdefault(key, []).append(item)
        # Visual-twin candidates in one set ("l1" beside "I1", group
        # "ace" beside "асе") attest one source twice as two
        # independent memories under exact keys (probed 2026-12-16):
        # ambiguous identity, neither twin is admitted. Matching
        # stays exact -- a lone twin-shaped candidate still admits.
        skeleton = tuple(_identity_key(part) for part in key)
        owner = skeleton_owner.setdefault(skeleton, key)
        if owner != key:
            conflicted.add(owner)
            conflicted.add(key)
            by_key.pop(owner, None)
            by_key.pop(key, None)
            continue
        raw = dict.get(item, RAW_TEXT)
        raw_parts = _plain_seq(raw) if raw is not None else None
        # Classify-and-rebuild each part exactly once: re-asking a
        # stateful __class__ flips str->int and crashed the budget sums.
        plain_parts = ([_plain_str(part) for part in raw_parts]
                       if raw_parts is not None else None)
        if raw is None:
            value = None
        elif (plain_parts is not None and len(plain_parts) == 2
              and all(part is not None for part in plain_parts)
              and all(_utf8_encodable(part) for part in plain_parts)
              and sum(len(part) for part in plain_parts) <= 16_000_000
              and sum(len(part) for part in plain_parts) <= raw_budget):
            value = plain_parts
            raw_budget -= sum(len(part) for part in value)
        else:
            # A string raw used to split into [first, second] characters and a
            # short list crashed; malformed freshness proof excludes the item.
            conflicted.add(key)
            by_key.pop(key, None)
            continue
        if key in by_key and by_key[key] != value:
            # Duplicate keys with different freshness proof: last-wins used to
            # drop the checked copy. Ambiguous identity is not admitted.
            conflicted.add(key)
            by_key.pop(key, None)
        elif key not in conflicted:
            by_key[key] = value
    if not by_key:
        return set()
    keys = set(by_key)
    rows = [{"kind": kind, "uuid": uuid, "group_id": group,
             "check": by_key[(kind, uuid, group)] is not None,
             "t1": (by_key[(kind, uuid, group)] or ["", ""])[0],
             "t2": (by_key[(kind, uuid, group)] or ["", ""])[1]} for kind, uuid, group in sorted(keys)]
    # Chat-derived episode: kind, source, or (Graphiti shape) name. A chat
    # episode is never a primary source for a derived object, because the
    # extraction saw the assistant segment too.
    def _chat(alias: str) -> str:
        return (f"(coalesce({alias}.episode_kind,'') IN ['chat_turn','chat_summary']"
                f" OR coalesce({alias}.source_description,'') = 'chat'"
                f" OR coalesce({alias}.name,'') IN ['chat_turn','chat_summary'])")

    primary_e = ("(e.group_id = candidate.group_id AND " + visible_node("e")
                 + " AND NOT " + _chat("e") + ")")
    result = await _execute(graphiti,
        """
        UNWIND $candidates AS candidate
        CALL (candidate) {
            MATCH (n:Episodic {uuid:candidate.uuid})
            WHERE candidate.kind='episode' AND n.group_id=candidate.group_id AND """ + visible_node("n") + """
            RETURN n.uuid AS uuid, coalesce(n.content, n.summary, '') AS d1, '' AS d2,
                   NOT """ + _chat("n") + """ AS primary
            UNION ALL
            MATCH (n:Entity {uuid:candidate.uuid})
            WHERE candidate.kind='entity' AND n.group_id=candidate.group_id AND """ + visible_node("n") + """
            RETURN n.uuid AS uuid, coalesce(n.name,'') AS d1, coalesce(n.summary,'') AS d2,
                   EXISTS { MATCH (e:Episodic)-[:MENTIONS]->(n) WHERE """ + primary_e + """ } AS primary
            UNION ALL
            MATCH (n:Community {uuid:candidate.uuid})
            WHERE candidate.kind='community' AND n.group_id=candidate.group_id AND """ + visible_node("n") + """
            RETURN n.uuid AS uuid, coalesce(n.name,'') AS d1, coalesce(n.summary,'') AS d2,
                   EXISTS { MATCH (n)-[:HAS_MEMBER]->(m:Entity)<-[:MENTIONS]-(e:Episodic)
                            WHERE m.group_id = candidate.group_id AND """ + visible_node("m")
        + " AND " + primary_e + """ } AS primary
            UNION ALL
            MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity)
            WHERE candidate.kind='edge' AND r.uuid=candidate.uuid
              AND r.group_id=candidate.group_id
              AND s.group_id=candidate.group_id AND t.group_id=candidate.group_id
              AND """ + visible_edge("r", "s", "t") + """
            RETURN r.uuid AS uuid, coalesce(r.fact,'') AS d1, coalesce(r.name,'') AS d2,
                   EXISTS { MATCH (e:Episodic)
                            WHERE (e.uuid IN coalesce(r.episodes,[])
                                   OR r.uuid IN coalesce(e.entity_edges,[]))
                              AND """ + primary_e + """ } AS primary
        }
        WITH candidate, count(uuid) AS matches, head(collect(d1)) AS d1, head(collect(d2)) AS d2,
             head(collect(primary)) AS primary
        WHERE matches=1 AND (NOT candidate.check OR (d1 = candidate.t1 AND d2 = candidate.t2))
        RETURN candidate.kind AS kind, candidate.uuid AS uuid, candidate.group_id AS group_id,
               primary AS primary
        """,
        candidates=rows,
    )
    admitted = set()
    primary_keys: set[tuple[str, str, str]] = set()
    for row in _records(result, "candidate admission"):
        key = candidate_key({"type": _row_get(row, "kind"), "uuid": _row_get(row, "uuid"),
                             "group_id": _row_get(row, "group_id")})
        if key != _INVALID_CANDIDATE and key in keys:
            admitted.add(key)
            if _row_get(row, "primary") is True:  # exact bool, not truthy
                primary_keys.add(key)
    admitted &= keys
    for key in admitted & primary_keys:
        for item in items_by_key.get(key, []):
            dict.__setitem__(item, "primary_source", True)
    return admitted
