import logging
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from core.text_utils import is_mixed_script_identifier
from core.text_utils import IDENTITY_RARE_GLYPH_SKELETON
from core.text_utils import MC_VIRAMA_GLYPHS
from core.text_utils import safe_type_name

logger = logging.getLogger(__name__)

def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, HOLES=20/40 direct
    # escapes) escaped verbatim with its message -- replacing the
    # degraded-error filter result, the malformed-results accounting
    # and the entity/edge validation outcome; warning sites inside
    # the validation try also reclassified a plain drop as errored.
    # Same guard as core.memory_ops/core.task_registry. The logger
    # call itself is sync with no await point, so no genuine
    # cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass


def _real_isinstance(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped the
    # direct helpers (_clean_str/_clean_text/_field) verbatim with its
    # secret, a spoofed __class__=str/dict crashed the unbound base
    # reads (str.__len__, dict.items) with raw TypeError and was
    # misclassified errored instead of a clean drop, and a real
    # frozenset lying __class__=set lost its honest records
    # (2026-12-17 probe: 22/43). Real-type classification never
    # consults __class__: honest subclasses still pass and read via
    # the base class, anything else is honestly "not that type".
    # Same mirror as core.context_guard/core.chat_persistence.
    return issubclass(type(value), types)


# Read/filter outcome statuses (aligned with core.context_guard vocabulary).
FILTER_OK = "OK"
FILTER_EMPTY = "EMPTY"
FILTER_PARTIAL = "PARTIAL"
FILTER_DEGRADED_ERROR = "DEGRADED_ERROR"


class _ValidationError(Exception):
    """Internal marker: validation raised, distinct from 'invalid/missing fields'."""


_MAX_LABEL_CHARS = 512
_MAX_TEXT_CHARS = 20_000
_MAX_ITEMS = 10_000

# Glyphs that render blank but are not Cc/Cf: braille blank, Hangul
# fillers, object replacement, combining grapheme joiner, Khmer
# inherent vowels. Beside a real identity they mint an invisible twin
# ("u1" + U+2800 delivered next to "u1" as a second entity, dropped=0);
# alone they attest an identity/name with nothing visible in it.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank + null notehead (2026-12-16 probe).
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) twinned human names past the identifier check.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc-category viramas / musical stems render as nothing beside a base
# letter, so "u1" + U+A9C0 minted an invisible twin entity beside "u1"
# (same set refused in identity/config/instance/authorship). Visible Mc
# vowel signs (e.g. Devanagari U+093E) stay legal.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    # Co (private use) and Cn (noncharacters/unassigned) have no agreed
    # rendering either: same twin/phantom-identity problem. Me enclosing
    # marks (keycap U+20E3 kin) likewise only decorate a base glyph, so
    # "Velan" + Me is a twin name, not a second person.
    return (
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in {"Co", "Cn", "Me"}
    )


def _plain_str(value: str, limit: Optional[int] = None) -> str:
    """Rebuild a plain str from the stored characters.

    A str subclass can override strip()/__getitem__/__iter__ and forge
    the value validation sees (EvilStrip("BAD\\nX").strip() == "u1"
    minted a clean identity). Slicing through str.__getitem__ reads the
    real characters and bounds the copy for huge inputs.
    """
    if limit is None:
        return str.__getitem__(value, slice(None))
    return str.__getitem__(value, slice(0, limit))


def _clean_str(
    value: Any, *, identifier: bool = False, compact: bool = False
) -> Optional[str]:
    """A usable identifier/label, returned stripped and inert.

    Padding must not mint a look-alike identity (" u1 " vs "u1" would
    bypass duplicate/conflict detection), and control/format characters
    (bidi overrides, zero-width marks, lone surrogates) must not pass as
    part of an identity or label. Zl/Zp line/paragraph separators are
    line breaks to log/report renderers, so they are refused too. NFC
    composition stops decomposed twins (Cafe + combining acute) from
    passing as a second identity beside the composed form. Identifier
    fields additionally refuse internal whitespace and mixed confusable
    scripts (a Cyrillic o in "project" is a parallel identity); human
    names keep both.
    """
    if not _real_isinstance(value, str):
        return None
    # Bound before copying: legitimate padding is small, a megabyte of
    # spaces around a label is a flood, not a label.
    if str.__len__(value) > _MAX_LABEL_CHARS * 8:
        return None
    cleaned = unicodedata.normalize("NFC", _plain_str(value)).strip()
    if not cleaned or len(cleaned) > _MAX_LABEL_CHARS:
        return None
    if any(
        unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        and ch not in ("\u200c", "\u200d")
        for ch in cleaned
    ):
        return None
    if any(_is_invisible(ch) for ch in cleaned):
        return None
    # A label of only combining marks / punctuation-space has no visible
    # base: it attests a name or identity nothing can be recognised by.
    # Emoji (So), Cyrillic and accented letters are visible bases; a bare
    # currency/math symbol ("$") is not — "$100" stays legal via its digits.
    if not any(
        unicodedata.category(ch)[0] in "LN"
        or unicodedata.category(ch) == "So"
        for ch in cleaned
    ):
        return None
    # NFKC-compatibility twins (fullwidth/math-bold/circled/ligature/
    # superscript/micro) render as the plain uuid/type yet mint a
    # parallel identity; human names keep them as prose.
    if identifier and unicodedata.normalize("NFKC", cleaned) != cleaned:
        return None
    # ZWNJ/ZWJ are meaningful in human names, but in an identifier they
    # are invisible twin-makers ("u\u200d1" beside "u1" is a second
    # identity that renders as the first).
    if identifier and any(ch in ("\u200c", "\u200d") for ch in cleaned):
        return None
    # Variation selectors likewise: meaningful after an emoji in a human
    # name, invisible twin-makers inside an identifier. Refuse by rule,
    # not by incidental mixed-script detection.
    if identifier and any(
        "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
        for ch in cleaned
    ):
        return None
    if compact and any(ch.isspace() for ch in cleaned):
        return None
    if identifier and is_mixed_script_identifier(cleaned):
        return None
    return cleaned


def _clean_text_checked(value: Any) -> Tuple[str, bool, bool]:
    """(text, truncated, invalid): silent loss must be attestable.

    Cleaning runs over the whole stated text (scan-capped) before the
    length cap, so invisible padding cannot evict visible tail text,
    and any cleaned character beyond the cap sets truncated instead
    of vanishing beside a "complete" attestation. A present non-str
    is invalid, distinct from a missing/None field.
    """
    if value is None:
        return "", False, False
    if not _real_isinstance(value, str):
        return "", False, True
    scan_cap = _MAX_TEXT_CHARS * 50
    truncated = str.__len__(value) > scan_cap
    out = []
    kept = 0
    for ch in _plain_str(value, scan_cap):
        if 0xD800 <= ord(ch) <= 0xDFFF:
            piece = "\ufffd"
        elif unicodedata.category(ch) in {"Zl", "Zp"}:
            piece = "\n"
        elif unicodedata.category(ch) == "Cf" and ch not in ("\u200c", "\u200d"):
            continue
        elif _is_invisible(ch):
            continue
        elif unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t"):
            continue
        else:
            piece = ch
        if kept >= _MAX_TEXT_CHARS:
            truncated = True
            break
        out.append(piece)
        kept += 1
    text = unicodedata.normalize("NFC", "".join(out))
    if len(text) > _MAX_TEXT_CHARS:
        # NFC expansion (U+0344 -> two combining marks) grew the kept
        # text past the cap after counting: "1\u0344"*10000 delivered
        # a 30000-char summary with no truncated flag.
        text = text[:_MAX_TEXT_CHARS]
        truncated = True
    if not text and any(not ch.isspace()
                        for ch in _plain_str(value, scan_cap)):
        # Invisible/control-only text silently emptied beside OK:
        # the whole stated content was lost, attest it as invalid.
        # Honest blank text stays clean.
        return "", truncated, True
    return text, truncated, False


def _clean_text(value: Any) -> str:
    """Bounded free text (summary/fact): non-strings become empty.

    Format characters that reorder/hide text are dropped (ZWNJ/ZWJ kept:
    they are meaningful in Persian/emoji), lone surrogates become U+FFFD
    so the result is always UTF-8 encodable, and length is capped so one
    provider record cannot flood downstream context. Other Cc controls
    (NUL, ESC, CR) are dropped too: summary/fact reach logs, terminals
    and prompts, where ESC/CR forge or erase lines; only newline and
    tab survive. Zl/Zp become plain newlines. NFC composition keeps a
    decomposed fact from deduping as a second truth beside its composed
    twin. The slice goes through str.__getitem__ so a subclass cannot
    forge the text validation sees.
    """
    if not _real_isinstance(value, str):
        return ""
    out = []
    for ch in _plain_str(value, _MAX_TEXT_CHARS):
        if 0xD800 <= ord(ch) <= 0xDFFF:
            out.append("\ufffd")
        elif unicodedata.category(ch) in {"Zl", "Zp"}:
            out.append("\n")
        elif unicodedata.category(ch) == "Cf" and ch not in ("\u200c", "\u200d"):
            continue
        elif _is_invisible(ch):
            # Blank/private-use/noncharacter glyphs in a summary or fact
            # hide text from every renderer while keeping it in prompts
            # and dedupe keys: drop like other format characters.
            continue
        elif unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t"):
            continue
        else:
            out.append(ch)
    # Same NFC-expansion cap as _clean_text_checked.
    return unicodedata.normalize("NFC", "".join(out))[:_MAX_TEXT_CHARS]


# Visual-twin skeleton (same registries as core.observer/access_gate):
# casefold alone let "l1" beside "I1", "O0" beside "00" and all-Cyrillic
# "асе" beside Latin "ace" through as two entities/edges rendering as
# one identity. Upper twins fold before casefold so В/B, Н/H, Т/T
# survive (their lowercase forms are not look-alikes). Same-script
# l/I/1 and O/0 fold too; S/5, Z/2, B/8 and multi-glyph rn/m, cl/d
# stay distinct. Dedupe key only — stored ids remain verbatim, and a
# singleton twin-shaped id stays valid.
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


def _field(item: Any, key: str) -> Any:
    if _real_isinstance(item, dict):
        # Read stored pairs with exact plain-str keys: dict.get let a
        # forged-hash/eq key stored as "xxx" answer for "uuid" and
        # mint an entity the mapping never held.
        for stored_key, stored_value in dict.items(item):
            if type(stored_key) is str and stored_key == key:
                return stored_value
        return None
    return getattr(item, key, None)


def _result_field(results: Any, extracted: str, native: str, missing: Any) -> Any:
    """One side of an extraction, or ``missing`` when it is not stated.

    graphiti_core's own AddEpisodeResults calls the two sides ``nodes`` and
    ``edges``; it never had the ``extracted_*`` names, so every real ingest
    was attested as errored on both sides although nothing was lost.
    """
    found = getattr(results, extracted, missing)
    return getattr(results, native, missing) if found is missing else found


def _edge_relationship_type(item: Any) -> Any:
    """The stated type; a graphiti_core EntityEdge states it as ``name``."""
    if _real_isinstance(item, dict):
        return _field(item, "relationship_type")
    missing = object()
    stated = getattr(item, "relationship_type", missing)
    return getattr(item, "name", None) if stated is missing else stated


def safe_entity(item: Any) -> Optional[Dict[str, Any]]:
    """Backward-compatible wrapper: returns None for invalid OR errored items.

    Use ``_entity_checked`` when the caller must distinguish the two.
    """
    try:
        return _entity_checked(item)
    except _ValidationError:
        return None


def _entity_checked(item: Any) -> Optional[Dict[str, Any]]:
    """
    Safely extracts and validates an entity from Graphiti result.
    Returns a fresh dict with only the known string fields, or None.

    The input is never returned as-is: a mutable alias would let later
    mutation rewrite what was validated, and extra fields (nested objects,
    non-string uuid/name) must not pass through as if checked. Field values
    are never logged raw — a name with newlines would forge log lines.
    """
    if item is None:
        return None

    try:
        uuid = _clean_str(_field(item, "uuid"), identifier=True, compact=True)
        name = _clean_str(_field(item, "name"))
        if uuid is None or name is None:
            _safe_log("warning", 
                "Skipping entity with missing/invalid fields: uuid_ok=%s name_ok=%s",
                uuid is not None, name is not None,
            )
            return None
        summary = _field(item, "summary")
        raw_node_type = _field(item, "node_type")
        node_type = _clean_str(raw_node_type, identifier=True, compact=True)
        if node_type is None and raw_node_type is not None and not (
            _real_isinstance(raw_node_type, str)
            and str.__len__(raw_node_type) <= _MAX_LABEL_CHARS * 8
            and not _plain_str(raw_node_type).strip()
        ):
            # A present-but-invalid type must not be silently attested
            # as "Entity": that invents a classification the provider
            # never made. Only a missing/blank type defaults.
            _safe_log("warning", "Skipping entity with invalid node_type")
            return None
        summary_text, summary_truncated, summary_invalid = \
            _clean_text_checked(summary)
        entity = {
            "uuid": uuid,
            "name": name,
            "summary": summary_text,
            "node_type": node_type or "Entity",
        }
        if summary_truncated:
            entity["summary_truncated"] = True
        if summary_invalid:
            entity["summary_invalid"] = True
        return entity
    except BaseException as e:
        # Provider property/__class__ can throw KeyboardInterrupt /
        # SystemExit / custom BaseException verbatim with its secret
        # (2026-12-17 probe, 28/28 surfaces); sync surface, no await
        # point, so no genuine cancellation is swallowed. from None:
        # the cause chain must not retain the secret-bearing original.
        _safe_log("error", "Error validating entity: %s", safe_type_name(e))
        raise _ValidationError(safe_type_name(e)) from None


def safe_edge(item: Any) -> Optional[Dict[str, Any]]:
    """Backward-compatible wrapper; see ``_edge_checked``."""
    try:
        return _edge_checked(item)
    except _ValidationError:
        return None


def _edge_checked(item: Any) -> Optional[Dict[str, Any]]:
    """
    Safely extracts and validates an edge from Graphiti result.
    Dict and object forms are both accepted, as with entities.
    """
    if item is None:
        return None

    try:
        source = _clean_str(
            _field(item, "source_node_uuid"), identifier=True, compact=True
        )
        target = _clean_str(
            _field(item, "target_node_uuid"), identifier=True, compact=True
        )
        rel_type = _clean_str(
            _edge_relationship_type(item), identifier=True, compact=True
        )
        if source is None or target is None or rel_type is None:
            _safe_log("warning", 
                "Skipping edge with missing/invalid fields: source_ok=%s target_ok=%s type_ok=%s",
                source is not None, target is not None, rel_type is not None,
            )
            return None
        fact = _field(item, "fact")
        fact_text, fact_truncated, fact_invalid = _clean_text_checked(fact)
        edge = {
            "source_node_uuid": source,
            "target_node_uuid": target,
            "relationship_type": rel_type,
            "fact": fact_text,
        }
        if fact_truncated:
            edge["fact_truncated"] = True
            # Dedupe must not merge facts differing only past the cap:
            # carry a hash of the full stated fact for the filter key.
            import hashlib
            edge["_fact_full_hash"] = hashlib.sha256(
                _plain_str(fact, _MAX_TEXT_CHARS * 50).encode(
                    "utf-8", "surrogatepass")
            ).hexdigest()
        if fact_invalid:
            edge["fact_invalid"] = True
        return edge
    except BaseException as e:
        # Same provider BaseException surface as _entity_checked.
        _safe_log("error", "Error validating edge: %s", safe_type_name(e))
        raise _ValidationError(safe_type_name(e)) from None


def _as_item_list(value: Any) -> Tuple[Optional[List[Any]], int]:
    """Coerce a provider container to a list, or (None, min_dropped).

    A string/dict is not a list of entities (iterating it would invent
    per-character/per-key drops); a generator is fine and is materialised
    once so counts stay truthful instead of crashing on len(). On
    failure the second value is a lower bound on records that existed
    but were not delivered (collected-so-far plus the one that broke
    the bound/stream): reporting dropped=0 beside errored=1 made the
    caller's invalid = dropped - errored go negative and hid the loss.
    """
    if value is None:
        # A present-but-None container has not established an empty
        # extraction, same as a missing field.
        return None, 1
    items: List[Any] = []
    try:
        # isinstance itself consults a hostile __class__ property, and
        # a foreign iterator can throw BaseException mid-stream: both
        # escaped verbatim with their secret (2026-12-17 probe). Sync
        # surface, no await point, so nothing genuine is swallowed.
        if _real_isinstance(value, (str, bytes, dict)):
            return None, 1
        # A list/tuple/set subclass can override __iter__ and invent
        # records its stored contents do not hold (an empty EvilList
        # attested a "Ghost" entity). Read stored items via base class.
        if _real_isinstance(value, list):
            iterable: Any = list.__iter__(value)
        elif _real_isinstance(value, tuple):
            iterable = tuple.__iter__(value)
        elif _real_isinstance(value, (set, frozenset)):
            iterable = set.__iter__(value) if _real_isinstance(value, set) else frozenset.__iter__(value)
        else:
            iterable = value
        # Bounded materialisation: an endless/huge provider container must
        # degrade honestly, not hang or exhaust memory in a sync loop.
        for item in iterable:
            if len(items) >= _MAX_ITEMS:
                return None, len(items) + 1
            items.append(item)
        return items, 0
    except BaseException:
        return None, len(items) + 1


def filter_graphiti_results(results: Any) -> Dict[str, List]:
    """
    Filters entities and edges from Graphiti AddEpisodeResults.

    Duplicate entity UUIDs keep the first occurrence only: an exact repeat
    is not extra evidence, and the same UUID with a different name is a
    conflict that must surface as dropped, never as two truths. The same
    holds for exact duplicate edges.
    """
    entities: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    errored_entities = 0
    errored_edges = 0

    min_dropped_entities = 0
    min_dropped_edges = 0
    # A malformed results object (None, a dict, a bare string/list) or
    # one missing the extraction fields has not established that
    # extraction was empty: reporting EMPTY/dropped=0 attested a clean
    # extraction that never happened. Each missing side errors.
    _missing = object()
    try:
        # isinstance consults a hostile __class__ property; that
        # BaseException escaped verbatim (2026-12-17 probe).
        _malformed = results is None or _real_isinstance(
            results, (str, bytes, dict, list, tuple, set, frozenset)
        )
    except BaseException:
        _malformed = True
    if _malformed:
        raw_entities, min_dropped_entities = None, 1
        raw_edges, min_dropped_edges = None, 1
        _safe_log("error", "Malformed Graphiti results object: %s", safe_type_name(results))
    else:
        try:
            found_entities = _result_field(
                results, "extracted_entities", "nodes", _missing)
            if found_entities is _missing:
                raw_entities, min_dropped_entities = None, 1
            else:
                raw_entities, min_dropped_entities = _as_item_list(found_entities)
        except BaseException as e:  # property raised (incl. forged BaseException): extraction not established
            _safe_log("error", "Error reading extracted_entities: %s", safe_type_name(e))
            raw_entities, min_dropped_entities = None, 1
        try:
            found_edges = _result_field(
                results, "extracted_edges", "edges", _missing)
            if found_edges is _missing:
                raw_edges, min_dropped_edges = None, 1
            else:
                raw_edges, min_dropped_edges = _as_item_list(found_edges)
        except BaseException as e:
            _safe_log("error", "Error reading extracted_edges: %s", safe_type_name(e))
            raw_edges, min_dropped_edges = None, 1
    if raw_entities is None:
        errored_entities += 1
        raw_entities = []
    if raw_edges is None:
        errored_edges += 1
        raw_edges = []

    seen_uuids = set()
    for ent in raw_entities:
        try:
            s_ent = _entity_checked(ent)
        except _ValidationError:
            errored_entities += 1
            continue
        # Case/visual twins ("u1" beside "U1", "l1" beside "I1",
        # Cyrillic "асе" beside Latin "ace") are one identity to every
        # reader downstream; delivering both mints a parallel entity.
        # First occurrence wins, twin counts dropped.
        if s_ent and _identity_key(s_ent["uuid"]) not in seen_uuids:
            seen_uuids.add(_identity_key(s_ent["uuid"]))
            entities.append(s_ent)

    seen_edges = set()
    for edge in raw_edges:
        try:
            s_edge = _edge_checked(edge)
        except _ValidationError:
            errored_edges += 1
            continue
        if s_edge:
            key = (
                _identity_key(s_edge["source_node_uuid"]),
                _identity_key(s_edge["target_node_uuid"]),
                _identity_key(s_edge["relationship_type"]),
                s_edge.get("_fact_full_hash", s_edge["fact"]),
            )
            if key not in seen_edges:
                seen_edges.add(key)
                s_edge.pop("_fact_full_hash", None)
                edges.append(s_edge)

    # dropped counts every record not delivered, errored included, so
    # the caller's invalid = dropped - errored never goes negative;
    # a failed container contributes its lower bound.
    dropped_entities = max(
        len(raw_entities) - len(entities), min_dropped_entities, errored_entities
    )
    dropped_edges = max(
        len(raw_edges) - len(edges), min_dropped_edges, errored_edges
    )
    truncated_entities = sum(
        1 for e in entities
        if e.get("summary_truncated") or e.get("summary_invalid"))
    truncated_edges = sum(
        1 for e in edges
        if e.get("fact_truncated") or e.get("fact_invalid"))
    if errored_entities or errored_edges \
            or truncated_entities or truncated_edges:
        status = FILTER_DEGRADED_ERROR
    elif dropped_entities or dropped_edges:
        # Drops beside OK/EMPTY fooled status-only callers into
        # attesting a clean extraction that lost records.
        status = FILTER_PARTIAL
    elif entities or edges:
        status = FILTER_OK
    else:
        status = FILTER_EMPTY

    if dropped_entities > 0 or dropped_edges > 0:
        _safe_log("warning", 
            "Dropped malformed graph elements: entities=%s, edges=%s",
            dropped_entities, dropped_edges,
        )

    return {
        "entities": entities,
        "edges": edges,
        "dropped_entities": dropped_entities,
        "dropped_edges": dropped_edges,
        "errored_entities": errored_entities,
        "errored_edges": errored_edges,
        "truncated_entities": truncated_entities,
        "truncated_edges": truncated_edges,
        "status": status,
    }
