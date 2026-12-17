"""Preview-first external memory import.

Imported material is isolated in the `imports` namespace and treated as
untrusted input. Importing does not grant durable-promotion authority.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any
from core.driver_bounds import bounded_await
from core.text_utils import IDENTITY_RARE_GLYPH_SKELETON
from core.text_utils import MC_VIRAMA_GLYPHS
from core.text_utils import safe_type_name
from core.text_utils import strict_json_float
from core.text_utils import strip_invisible_glyphs

# NOTE: knowledge.ingest is imported lazily in apply_import_plan. A top-level
# import made `import core.memory_import` crash in a fresh interpreter:
# knowledge/__init__ -> knowledge.retrieval -> core.memory_import (partially
# initialized, IMPORT_GROUP_ID not yet defined). Preview must not need ingest.
MAX_IMPORT_BYTES = 10 * 1024 * 1024
MAX_IMPORT_ENTRIES = 5000
# Raw extracted snippets before dedupe: a 10 MB file of 2M copies of "a"
# otherwise amplifies to ~90 MB RSS before the unique-entry cap can bite.
MAX_IMPORT_RAW_TEXTS = 100_000
MAX_IMPORT_DEPTH = 64
MAX_IMPORT_WARNINGS = 100
MAX_IMPORT_WARNING_CHARS = 1000
MAX_IMPORT_COUNT = 1_000_000
IMPORT_GROUP_ID = "imports"
_SOURCE_TYPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
ingest_text_document = None  # resolved lazily in apply_import_plan (see above)
# Ingest warnings examined per entry; the rest are counted as omitted
# without iterating an unbounded summary list.
MAX_IMPORT_WARNINGS_EXAMINED = 10_000
# Per-entry ingest budget (2026-12-16 probe): a cancel-swallowing ingest
# hung apply_import_plan forever and a forged late summary could attest
# APPLIED. 600s matches the add_episode budget in scripts/manual; a
# timeout is outcome-unknown (the abandoned ingest may still land), so
# the entry is never counted and remaining entries are not attempted
# against a hung backend (5000 entries x budget is not a fast answer).
INGEST_TIMEOUT_S = 600.0


def _real_isinstance(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising a
    # BaseException escaped verbatim with its secret, and a spoofed
    # __class__ (str/list/dict/Path/bool) crashed the base-class reads
    # with raw TypeError/AttributeError (2026-12-17 probe: 11/13 holes
    # across _dict_get/_extract_json_text/build_import_plan/
    # apply_import_plan). Real-type classification never consults
    # __class__: honest subclasses still read via the base class,
    # anything else is honestly "not that type".
    return issubclass(type(value), types)


def _dict_get(mapping: Any, key: str, default: Any = None) -> Any:
    # Base-class read: a dict subclass overriding get() must not attest
    # origin/group/preview values that differ from its stored ones. A
    # forged-hash/eq key stored as "zzz" answered for "added" through
    # dict.get, so read stored pairs and match exact plain-str keys.
    if _real_isinstance(mapping, dict):
        for stored_key, stored_value in dict.items(mapping):
            if type(stored_key) is str and stored_key == key:
                return stored_value
    return default


def _exact_seq(value: Any) -> list | None:
    # Exact list/tuple snapshot via the base iterator: a list subclass
    # overriding __iter__/__len__ otherwise invents payload entries that
    # were never previewed (or hides the real ones).
    if type(value) is list:
        return list(list.__iter__(value))
    if type(value) is tuple:
        return list(tuple.__iter__(value))
    return None


# Glyphs with no agreed visible rendering: blank-width characters plus
# private-use (Co) and noncharacter/unassigned (Cn) code points. Left in
# imported text they mint visually identical twins ("fact" beside
# "fact<U+2800>") that dedupe cannot fold, and invisible-only entries
# that preview attests as real memory.
# Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
# notehead (U+1D159, So) render as nothing too: "fact<blank>" minted a
# twin entry and a blank-only string previewed as real memory. The
# lost sign U+13443 / real notehead U+1D158 are visible, stay legal.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159"
)
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) twin an imported note the same way; cleaning drops
# them so the twin folds into the honest entry instead of beside it.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456))
)
# ZWJ/ZWNJ are meaningful in emoji sequences and Persian/Arabic script;
# every other format character (bidi overrides, soft hyphen, tags,
# variation selectors) only hides or reorders what preview shows.
_KEPT_FORMAT = frozenset("\u200c\u200d")
# Mc-category viramas / musical stems render with no visible glyph of
# their own after a base letter, so category checks alone let them mint
# invisible twins ("fact" beside "fact<U+A9C0>") that dedupe cannot fold.
# Visible Mc vowel signs (e.g. U+093E) are not in this set and stay.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    return (
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in {"Co", "Cn", "Me"}
    )


def _has_visible(text: str) -> bool:
    # A visible base character: letters/numbers/other symbols. Blank
    # glyphs are category So, so they must be excluded explicitly;
    # punctuation/currency alone ("...", "$") is not memory, and
    # combining marks alone render as a dotted-circle phantom.
    return any(
        ch not in _BLANK_GLYPHS
        and ch not in _FORMAT_MN
        and ch not in _MC_VIRAMAS
        and (
            unicodedata.category(ch)[0] in "LN"
            or unicodedata.category(ch) == "So"
        )
        for ch in text
    )


# Every line-break spelling folds to "\n": CR/CRLF/NEL/VT/FF and the
# Zl/Zp separators render as the same break, so keeping them apart
# minted dedupe twins ("a<U+2028>b" beside "a\nb"). Other Cc controls
# (NUL, BEL, ESC, DEL, C1) render as nothing or terminal escapes and
# are dropped; only "\n" and "\t" survive as honest text structure.
_LINE_BREAKS = frozenset("\r\x0b\x0c\x85\u2028\u2029")


def _joiner_is_meaningful(text: str, index: int) -> bool:
    """ZWJ/ZWNJ only where they actually join: edge, space-adjacent or
    Latin/Cyrillic-interior joiners render as nothing and twin a note
    ("fact<U+200D>" beside "fact"). Emoji ZWJ sequences, Indic
    virama+ZWJ conjuncts and Arabic-script ZWNJ stay legal."""
    if index == 0 or index == len(text) - 1:
        return False
    prev_ch, next_ch = text[index - 1], text[index + 1]
    if prev_ch.isspace() or next_ch.isspace():
        return False
    prev_cat = unicodedata.category(prev_ch)
    next_cat = unicodedata.category(next_ch)
    if text[index] == "\u200d":  # ZWJ
        return (
            prev_cat in {"So", "Sk", "Mn", "Mc"}
            or next_cat in {"So", "Sk"}
        )
    # ZWNJ: between letters of a joining script (Arabic/Hebrew/Indic
    # and neighbours, ord >= 0x0590), never inside Latin/Cyrillic.
    return (
        prev_cat.startswith("L")
        and next_cat.startswith("L")
        and (ord(prev_ch) >= 0x0590 or ord(next_ch) >= 0x0590)
    )


def _clean_import_text(text: str) -> str:
    """Canonical imported text: NFC, invisible glyphs dropped, Zs folded.

    What preview shows is what dedupe hashes and what apply may write;
    NFD/NBSP/invisible spellings of one note are one entry, not twins.
    """
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    out: list[str] = []
    for index, ch in enumerate(normalized):
        category = unicodedata.category(ch)
        if _is_invisible(ch):
            continue
        if ch in _LINE_BREAKS:
            out.append("\n")
            continue
        if category == "Cc" and ch not in "\n\t":
            continue
        if ch in _KEPT_FORMAT:
            if _joiner_is_meaningful(normalized, index):
                out.append(ch)
            continue
        if category == "Cf":
            continue
        if category == "Mn" and (
            "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
        ):
            continue  # variation selector: presentation only, twin-minting
        if category == "Zs":
            ch = " "
        out.append(ch)
    return "".join(out).strip()


def _neutralise_report_text(text: str) -> str:
    # Warnings/source_path echoed into the report must not carry bidi
    # overrides or invisible glyphs that spoof what the operator reads.
    head = text[:4096]
    # Single-line report text: Cc/Zl/Zp/Zs all fold to a space, so a
    # warning or path cannot forge extra report lines ("warn\nFORGED").
    return "".join(
        " "
        if unicodedata.category(ch) in {"Zs", "Zl", "Zp", "Cc"}
        else ch
        for ch in head
        if not _is_invisible(ch) and unicodedata.category(ch) != "Cf"
    )


def _plain_str(value: Any) -> str | None:
    # Exact str only: a subclass can lie in encode()/__getitem__/__format__,
    # so the digest/preview/source checked here would describe different
    # text than the stored characters handed to ingest.
    return value if type(value) is str else None


def _read_bounded(path: Path) -> str:
    # Bounded read, not stat-then-read: a file swapped/grown between the
    # size check and the read (TOCTOU) must not blow past the cap.
    with path.open("rb") as fh:
        raw = fh.read(MAX_IMPORT_BYTES + 1)
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError(f"import file exceeds {MAX_IMPORT_BYTES} bytes")
    # utf-8-sig: a BOM from a Windows export is framing, not content;
    # without this a legitimate .json export failed as "invalid JSON".
    return raw.decode("utf-8-sig")


def _reject_constant(name: str):
    # json.loads otherwise accepts NaN/Infinity literals that are not JSON.
    raise ValueError(f"invalid JSON constant: {name}")


def _no_duplicate_keys(pairs):
    # Duplicate keys are ambiguous: json.loads silently keeps the last,
    # so an earlier "content" would vanish without any trace in preview.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key in import: {key[:64]!r}")
        obj[key] = value
    return obj


def _loads(text: str):
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=strict_json_float,
            object_pairs_hook=_no_duplicate_keys,
        )
    except RecursionError as exc:
        raise ValueError("import JSON nested too deeply") from exc


# Tombstone markers (2026-12-16 probe): an export record carrying
# deleted/deleted_at/tombstone/status="deleted" was imported as live
# memory -- the deletion provenance was silently dropped and erased
# material resurrected in the imports namespace, preview showing no
# trace that the source had deleted it. A tombstoned record's whole
# subtree is now skipped (live siblings still import) and counted in
# the plan as skipped_deleted, so preview/apply attest the skip.
# Marker keys/values are compared by skeleton, not spelling: case,
# separators ("deleted-at", "deleted|at", "isDeleted"), fullwidth,
# invisible padding and Cyrillic/Greek/rare-glyph homoglyphs
# ("d<cyrillic-e>leted") all name the same marker. "archived" is not
# deletion and stays importable.
_TOMBSTONE_KEYS = frozenset({
    "deleted", "isdeleted", "deletedat", "softdeleted", "harddeleted",
    "tombstone", "tombstoned", "istombstone",
    "erased", "iserased", "erasedat",
    "removed", "isremoved", "removedat",
    "trashed", "istrashed", "purged",
})
_STATUS_KEYS = frozenset({"status", "state"})
_DELETED_STATUS_VALUES = frozenset({
    "deleted", "softdeleted", "harddeleted", "erased", "tombstoned",
    "removed", "trashed", "purged",
})
# Same local skeleton convention as core/identity.py: upper homoglyphs
# (plus the central rare-glyph registry) before casefold, lower after.
_MARKER_SKELETON_LOWER = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "ѕ": "s", "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "ι": "i", "κ": "k", "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_MARKER_SKELETON_UPPER = str.maketrans({
    **IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
# Only an explicit falsey marker value means "not deleted"
# (deleted=false, deleted_at=null, deleted="false"); anything else
# set on a tombstone key -- true, 1, a timestamp, a nested object --
# fails closed as deleted.
_FALSEY_MARKER_SKELETONS = frozenset(
    {"", "false", "no", "0", "null", "none", "off"})


def _compute_marker_skeleton(value: str) -> str:
    folded = unicodedata.normalize(
        "NFKC", strip_invisible_glyphs(value))
    folded = folded.translate(_MARKER_SKELETON_UPPER).casefold()
    folded = folded.translate(_MARKER_SKELETON_LOWER)
    skeleton = "".join(
        ch for ch in folded if "a" <= ch <= "z" or "0" <= ch <= "9")
    # Markers are short; a longer skeleton cannot be one.
    return skeleton if len(skeleton) <= 32 else ""


@functools.lru_cache(maxsize=4096)
def _marker_skeleton_cached(value: str) -> str:
    return _compute_marker_skeleton(value)


def _marker_skeleton(value: str) -> str:
    # Export keys repeat massively ("content", "deleted", ...), so
    # short values are cached; a long padded key/value is computed
    # uncached so it cannot pin megabytes in the cache.
    if len(value) <= 64:
        return _marker_skeleton_cached(value)
    return _compute_marker_skeleton(value)


def _marker_is_set(value: Any) -> bool:
    if value is None or value is False:
        return False
    if type(value) in (int, float):
        return value != 0
    if type(value) is str:
        return _marker_skeleton(value) not in _FALSEY_MARKER_SKELETONS
    return True


def _is_tombstone_record(mapping: dict) -> bool:
    for key, value in mapping.items():
        if type(key) is not str:
            continue
        skeleton = _marker_skeleton(key)
        if skeleton in _TOMBSTONE_KEYS:
            if _marker_is_set(value):
                return True
        elif skeleton in _STATUS_KEYS and type(value) is str:
            if _marker_skeleton(value) in _DELETED_STATUS_VALUES:
                return True
    return False


def _extract_json_text(
    value: Any,
    _depth: int = 0,
    _out: list[str] | None = None,
    _stats: list[int] | None = None,
) -> list[str]:
    """Extract human-readable text conservatively from common export shapes."""
    if _depth > MAX_IMPORT_DEPTH:
        raise ValueError("import JSON nested too deeply")
    texts: list[str] = [] if _out is None else _out
    if _real_isinstance(value, str):
        cleaned = str.strip(value)
        # Invisible-only/combining-only strings are not memory: counting
        # them attests phantom entries and lets an invisible "content"
        # field hide the real text in sibling fields.
        if cleaned and _has_visible(cleaned):
            # A lone surrogate (JSON "\ud800") cannot be encoded or stored;
            # refuse cleanly here instead of crashing later on .encode().
            try:
                cleaned.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("import text contains unpaired surrogates") from exc
            texts.append(cleaned)
            if len(texts) > MAX_IMPORT_RAW_TEXTS:
                raise ValueError(
                    f"import contains more than {MAX_IMPORT_RAW_TEXTS} raw entries; refusing"
                )
    elif _real_isinstance(value, list):
        for item in list.__iter__(value):
            _extract_json_text(item, _depth + 1, texts, _stats)
    elif _real_isinstance(value, dict):
        if _is_tombstone_record(value):
            # Deleted in the source: skip the whole subtree, never
            # resurrect its content (or nested records) as live
            # memory, and count the skip for the plan/report.
            if _stats is not None:
                _stats[0] += 1
            return texts
        # Prefer common content-bearing fields before recursively inspecting
        # values. A preferred field that yields no visible text (a number,
        # an invisible-only string) must not hide real text in siblings.
        preferred = ["content", "text", "message", "prompt", "response", "summary"]
        before = len(texts)
        for key in preferred:
            if dict.__contains__(value, key):
                _extract_json_text(dict.__getitem__(value, key), _depth + 1, texts, _stats)
        if len(texts) == before:
            for key, item in dict.items(value):
                if key not in preferred:
                    _extract_json_text(item, _depth + 1, texts, _stats)
    return texts


def build_import_plan(path: str, *, source_type: str = "auto") -> dict:
    """Parse one export into a bounded, side-effect-free import plan."""
    if not _real_isinstance(path, (str, Path)) or (
        _real_isinstance(path, Path) and type(path) not in (Path, type(Path()))
    ):
        raise ValueError("import path must be a string path")
    # Plain copy from stored characters: a str subclass must not steer
    # Path() or the plan's source_path through overridden methods.
    raw_path = path.as_posix() if _real_isinstance(path, Path) else path
    plain_path = str.__getitem__(raw_path, slice(None))
    target = Path(plain_path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(target)

    if type(source_type) is not str or not _SOURCE_TYPE.match(source_type):
        raise ValueError("source_type must be a short identifier")
    raw = _read_bounded(target)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    suffix = target.suffix.lower()
    detected = source_type if source_type != "auto" else suffix.lstrip(".") or "text"
    if not _SOURCE_TYPE.match(detected):
        detected = "text"

    skipped_deleted = [0]
    if suffix == ".json":
        try:
            texts = _extract_json_text(_loads(raw), _stats=skipped_deleted)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid JSON import") from exc
    elif suffix == ".jsonl":
        texts = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                _extract_json_text(
                    _loads(line), _out=texts, _stats=skipped_deleted)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
    else:
        texts = [raw.strip()] if raw.strip() else []

    # Preserve order while removing exact duplicate snippets from the plan.
    deduped: list[str] = []
    seen: set[str] = set()
    for text in texts:
        cleaned = _clean_import_text(text)
        if not cleaned or not _has_visible(cleaned):
            continue
        key = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
        if len(deduped) > MAX_IMPORT_ENTRIES:
            raise ValueError(f"import contains more than {MAX_IMPORT_ENTRIES} unique entries; refusing partial import")

    return {
        "mode": "PREVIEW",
        "source_path": str(target),
        "source_type": detected,
        "source_sha256": digest,
        "origin_class": "untrusted",
        "target_group_id": IMPORT_GROUP_ID,
        "entry_count": len(deduped),
        "skipped_deleted": skipped_deleted[0],
        "entries": [
            {
                "index": index,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "chars": len(text),
                "preview": text[:240],
            }
            for index, text in enumerate(deduped, start=1)
        ],
        "_payload": deduped,
        "writes_performed": False,
    }


def _count(value: Any) -> int:
    # A forged/buggy ingest summary must not attest 10**30 added entries;
    # exact int only, an int subclass can lie in comparisons.
    if type(value) is int and 0 < value <= MAX_IMPORT_COUNT:
        return value
    return 0


async def apply_import_plan(memory, plan: dict, *, apply: bool = False) -> dict:
    """Apply a previously built plan only when explicitly requested.

    The payload must match the previewed entries hash-for-hash: what was
    previewed is what may be written, nothing injected or replaced after.
    """
    if not _real_isinstance(plan, dict):
        raise ValueError("import plan must be a dict")
    # Exactly True writes. Truthiness made apply="false" perform the import.
    if not _real_isinstance(apply, bool):
        raise ValueError("apply must be True or False")
    # Snapshot through the base class, plain-str keys only: a dict subclass
    # overriding items()/get(), or a lying str-subclass key, must not leak
    # _payload into the public plan or attest fields it does not store.
    # Only fields a built plan carries may be echoed: a forged extra
    # claim (verified=True, promotion hints) must not ride the report.
    _public_keys = {
        "mode", "source_path", "source_type", "source_sha256",
        "origin_class", "target_group_id", "entry_count", "entries",
        "skipped_deleted", "writes_performed",
    }
    public_plan = {
        key: value
        for key, value in dict.items(plan)
        if type(key) is str and key in _public_keys
    }
    if type(public_plan.get("source_path")) is str:
        public_plan["source_path"] = _neutralise_report_text(
            public_plan["source_path"]
        )[:4096]
    elif "source_path" in public_plan:
        # A non-str source_path (nested forged claim dict) was echoed
        # verbatim into the report; only a bounded plain path attests.
        del public_plan["source_path"]
    if "skipped_deleted" in public_plan and (
        type(public_plan["skipped_deleted"]) is not int
        or not 0 <= public_plan["skipped_deleted"] <= MAX_IMPORT_COUNT
    ):
        # Only a bounded exact count attests; a forged claim object
        # must not ride the report.
        del public_plan["skipped_deleted"]
    # Every other public claim is validate-or-drop too (2026-12-17
    # probe): preview echoed origin_class="trusted",
    # target_group_id="owner", entry_count=999999 beside one entry,
    # a garbage source_sha256, a bidi source_type and entry-level
    # verified=True claims. Only values a built plan could carry
    # may attest; anything else is dropped, never echoed.
    if public_plan.get("origin_class") != "untrusted" \
            or type(public_plan.get("origin_class")) is not str:
        public_plan.pop("origin_class", None)
    if public_plan.get("target_group_id") != IMPORT_GROUP_ID \
            or type(public_plan.get("target_group_id")) is not str:
        public_plan.pop("target_group_id", None)
    _ptype = public_plan.get("source_type")
    if type(_ptype) is not str or not _SOURCE_TYPE.match(_ptype):
        public_plan.pop("source_type", None)
    _psha = public_plan.get("source_sha256")
    if type(_psha) is not str or not re.fullmatch(r"[0-9a-f]{64}", _psha):
        public_plan.pop("source_sha256", None)
    _raw_entries = _exact_seq(public_plan.get("entries"))
    _clean_entries: list[dict] | None = None
    if _raw_entries is not None and len(_raw_entries) <= MAX_IMPORT_ENTRIES:
        _clean_entries = []
        for _pos, _entry in enumerate(_raw_entries, start=1):
            if not _real_isinstance(_entry, dict):
                _clean_entries = None
                break
            _idx = _dict_get(_entry, "index")
            _esha = _dict_get(_entry, "sha256")
            _chars = _dict_get(_entry, "chars")
            _preview = _dict_get(_entry, "preview")
            if type(_idx) is not int or _idx != _pos \
                    or type(_esha) is not str \
                    or not re.fullmatch(r"[0-9a-f]{64}", _esha) \
                    or type(_chars) is not int \
                    or not 0 < _chars <= MAX_IMPORT_BYTES \
                    or type(_preview) is not str \
                    or len(_preview) > 240 \
                    or len(_preview) != min(_chars, 240):
                _clean_entries = None
                break
            # Rebuilt from validated fields only: extra claims
            # (verified/promotion hints) never ride the report.
            _clean_entries.append({
                "index": _idx,
                "sha256": _esha,
                "chars": _chars,
                "preview": _preview,
            })
    if _clean_entries is None:
        # Unattested entries and the count beside them both drop:
        # a bare count with no validated entries attests nothing.
        public_plan.pop("entries", None)
        public_plan.pop("entry_count", None)
    else:
        public_plan["entries"] = _clean_entries
        if public_plan.get("entry_count") != len(_clean_entries) \
                or type(public_plan.get("entry_count")) is not int:
            public_plan.pop("entry_count", None)
    if not apply:
        # Preview attests only itself: a forged plan claiming APPLIED /
        # writes_performed / promotion must not be echoed as fact.
        return {
            **public_plan,
            "mode": "PREVIEW",
            "writes_performed": False,
            "promotion_authorized": False,
        }
    if _plain_str(_dict_get(plan, "origin_class")) != "untrusted":
        raise ValueError("external imports must enter as origin_class=untrusted")
    if _plain_str(_dict_get(plan, "target_group_id")) != IMPORT_GROUP_ID:
        raise ValueError("external imports must enter the isolated imports namespace")
    payload = _exact_seq(_dict_get(plan, "_payload"))
    entries = _exact_seq(_dict_get(plan, "entries"))
    entry_count = _dict_get(plan, "entry_count")
    if payload is None or entries is None \
            or len(payload) != len(entries) \
            or type(entry_count) is not int \
            or entry_count != len(payload) \
            or len(payload) > MAX_IMPORT_ENTRIES:
        raise ValueError("import payload does not match the previewed plan")
    seen_digests: set[str] = set()
    validated_entries: list[dict] = []
    total_chars = 0
    for position, (text, entry) in enumerate(zip(payload, entries), start=1):
        # Build-time invariants: exact plain text, stripped, non-empty, and
        # the whole payload bounded by the import file cap. Anything else
        # could not have come from the previewed plan.
        if type(text) is not str or not _real_isinstance(entry, dict) \
                or not text or text != text.strip() \
                or text != _clean_import_text(text) \
                or not _has_visible(text):
            # Build canonicalises (NFC, invisible dropped, Zs folded) and
            # refuses phantom entries; a payload that is not already in
            # that form could not have come from the previewed plan.
            raise ValueError("import payload does not match the previewed plan")
        total_chars += len(text)
        if total_chars > MAX_IMPORT_BYTES:
            raise ValueError("import payload does not match the previewed plan")
        try:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        except UnicodeEncodeError as exc:
            raise ValueError("import payload does not match the previewed plan") from exc
        # The whole previewed entry must describe this text: a forged
        # preview/index/chars would otherwise be attested in APPLIED.
        # Duplicate payload texts bypass build-time dedupe, so refuse them.
        entry_index = _dict_get(entry, "index")
        entry_chars = _dict_get(entry, "chars")
        if _plain_str(_dict_get(entry, "sha256")) != digest or digest in seen_digests \
                or type(entry_index) is not int or entry_index != position \
                or type(entry_chars) is not int or entry_chars != len(text) \
                or _plain_str(_dict_get(entry, "preview")) != text[:240]:
            raise ValueError("import payload does not match the previewed plan")
        seen_digests.add(digest)
        validated_entries.append({
            "index": position,
            "sha256": digest,
            "chars": len(text),
            "preview": text[:240],
        })
    source_type = _plain_str(_dict_get(plan, "source_type", "unknown"))
    source_sha = _plain_str(_dict_get(plan, "source_sha256", ""))
    if source_type is None or not _SOURCE_TYPE.match(source_type) \
            or source_sha is None \
            or not re.fullmatch(r"[0-9a-f]{64}", source_sha):
        # Coercing invalid provenance to unknown/"" and still
        # attesting APPLIED wrote memory under a source that was
        # never established; refuse before any ingest.
        raise ValueError("import plan provenance does not match the previewed plan")
    skipped_deleted = _dict_get(plan, "skipped_deleted", 0)
    if type(skipped_deleted) is not int \
            or not 0 <= skipped_deleted <= MAX_IMPORT_COUNT:
        # The tombstone-skip count is provenance too: a forged value
        # must not attest beside APPLIED. Plans built before the
        # count existed carry no key and default to 0.
        raise ValueError("import plan provenance does not match the previewed plan")
    if not payload:
        return {
            **public_plan,
            "mode": "EMPTY",
            "origin_class": "untrusted",
            "target_group_id": IMPORT_GROUP_ID,
            "source_type": source_type,
            "source_sha256": source_sha,
            "entry_count": 0,
            "skipped_deleted": skipped_deleted,
            "entries": [],
            "added": 0,
            "skipped": 0,
            "warnings": [],
            "writes_performed": False,
            "promotion_authorized": False,
        }

    ingest = ingest_text_document
    if ingest is None:
        from knowledge.ingest import ingest_text_document as ingest

    added = 0
    skipped = 0
    warnings: list[str] = []
    warnings_dropped = 0
    degraded = False
    source = f"external_import:{source_type}:{source_sha[:16]}"
    for position, text in enumerate(payload, start=1):
        # Bypass the owner-default convenience wrapper so import provenance is
        # classified before Graphiti entity finalization, not repaired afterwards.
        async def _call_ingest():
            # Attribute reads inside the bounded call: a hostile
            # memory.graphiti/user_id property raising CancelledError
            # must not masquerade as outer cancellation.
            return await ingest(
                memory.graphiti,
                text,
                source_description=source,
                user_id=memory.user_id,
                group_id=IMPORT_GROUP_ID,
                origin_class="untrusted",
            )

        try:
            result = await bounded_await(_call_ingest(), INGEST_TIMEOUT_S)
        except TimeoutError:
            # Real budget expiry only (bounded_await converts a
            # driver-raised TimeoutError/self-cancel to RuntimeError):
            # outcome unknown, abandoned summary discarded, never
            # attested. Stop: a hung backend would burn the budget
            # again on every remaining entry.
            degraded = True
            remaining = len(payload) - position
            warnings.append(
                f"entry {position} ingest timed out: outcome unknown, "
                f"reconcile before re-import; {remaining} further "
                f"entries not attempted")
            break
        except Exception as exc:
            # A raw driver exception lost the whole report while
            # earlier entries were already written; record the failed
            # entry by type only and attest PARTIAL with counts so far.
            degraded = True
            warnings.append(
                f"entry {position} ingest failed: {safe_type_name(exc)}")
            continue
        if not _real_isinstance(result, dict):
            degraded = True
            warnings.append("ingest returned no summary for one entry")
            continue
        # The whole summary is the attestation: a failed/incomplete
        # ingest (status/completeness/failed/unconfirmed) or malformed
        # counts must degrade the report, never attest APPLIED with
        # silently zeroed or invented numbers.
        entry_added = _dict_get(result, "added")
        entry_skipped = _dict_get(result, "skipped")
        for raw_count in (entry_added, entry_skipped):
            if type(raw_count) is not int or not 0 <= raw_count <= MAX_IMPORT_COUNT:
                degraded = True
        added += _count(entry_added)
        skipped += _count(entry_skipped)
        # Exact plain str only: a subclass with lying __eq__/__ne__
        # ("failed" == "ok") attested a failed ingest as APPLIED.
        status = _dict_get(result, "status")
        if status is not None and (type(status) is not str
                                   or status != "ok"):
            degraded = True
        completeness = _dict_get(result, "completeness")
        if completeness is not None and (type(completeness) is not str
                                         or completeness != "complete"):
            degraded = True
        # The import was written as untrusted; a summary claiming a
        # foreign origin class must not attest APPLIED beside it.
        origin_class = _dict_get(result, "origin_class")
        if origin_class is not None and (type(origin_class) is not str
                                         or origin_class != "untrusted"):
            degraded = True
        accounted = _count(entry_added) + _count(entry_skipped)
        failed_chunks = 0
        for key in ("failed_chunks", "degraded_chunks",
                    "unconfirmed_writes", "unconfirmed_existing",
                    "skipped_claim_held"):
            raw = _dict_get(result, key)
            if raw is None:
                continue
            if type(raw) is not int or not 0 <= raw <= MAX_IMPORT_COUNT:
                degraded = True
            elif raw:
                degraded = True
                if key == "failed_chunks":
                    failed_chunks = raw
        # skipped_existing is the only skip that confirms storage;
        # it was never validated, so "skipped" attested APPLIED with
        # no chunk confirmed present and garbage counts passed.
        skipped_existing = _dict_get(result, "skipped_existing")
        if skipped_existing is not None and (
            type(skipped_existing) is not int
            or not 0 <= skipped_existing <= MAX_IMPORT_COUNT
            or skipped_existing > _count(entry_skipped)
        ):
            degraded = True
            skipped_existing = None
        chunks = _dict_get(result, "chunks")
        if chunks is not None:
            if (type(chunks) is not int or chunks <= 0
                    or chunks > MAX_IMPORT_COUNT):
                degraded = True
            elif accounted + failed_chunks != chunks:
                # Every chunk must be accounted exactly once: added,
                # skipped or failed. added=0/skipped=0/chunks=1 with
                # completeness="complete" silently lost the entry
                # beside APPLIED.
                degraded = True
            elif completeness == "complete" and (
                _count(entry_added) + (skipped_existing or 0) != chunks
            ):
                # "complete" means every chunk confirmed stored:
                # written now or already existing, nothing else.
                degraded = True
        raw_warnings = _dict_get(result, "warnings")
        if raw_warnings is not None and type(raw_warnings) not in (list, tuple):
            degraded = True
            raw_warnings = None
        if raw_warnings is not None:
            # Bounded without copying the whole list first: slice via
            # the base iterator, count the rest from the base length.
            from itertools import islice
            base = list if type(raw_warnings) is list else tuple
            examined = list(islice(
                base.__iter__(raw_warnings), MAX_IMPORT_WARNINGS_EXAMINED))
            warnings_dropped += base.__len__(raw_warnings) - len(examined)
            for warning in examined:
                if type(warning) is not str:
                    continue
                if len(warnings) >= MAX_IMPORT_WARNINGS:
                    warnings_dropped += 1
                    continue
                warnings.append(
                    _neutralise_report_text(warning)[:MAX_IMPORT_WARNING_CHARS]
                )
    if warnings_dropped:
        warnings.append(f"{warnings_dropped} further ingest warnings omitted")

    return {
        **public_plan,
        # Attest what was actually validated and written, not plan
        # claims: PARTIAL when any entry failed/degraded/unconfirmed,
        # writes only from confirmed added counts.
        "mode": "PARTIAL" if degraded else "APPLIED",
        "origin_class": "untrusted",
        "target_group_id": IMPORT_GROUP_ID,
        "source_type": source_type,
        "source_sha256": source_sha,
        "entry_count": len(payload),
        "skipped_deleted": skipped_deleted,
        "entries": validated_entries,
        "added": added,
        "skipped": skipped,
        "warnings": warnings,
        "writes_performed": added > 0,
        "promotion_authorized": False,
    }
