import logging
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from core.text_utils import is_mixed_script_identifier

logger = logging.getLogger(__name__)

# Read/filter outcome statuses (aligned with core.context_guard vocabulary).
FILTER_OK = "OK"
FILTER_EMPTY = "EMPTY"
FILTER_DEGRADED_ERROR = "DEGRADED_ERROR"


class _ValidationError(Exception):
    """Internal marker: validation raised, distinct from 'invalid/missing fields'."""


_MAX_LABEL_CHARS = 512
_MAX_TEXT_CHARS = 20_000
_MAX_ITEMS = 10_000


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
    if not isinstance(value, str):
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
    if compact and any(ch.isspace() for ch in cleaned):
        return None
    if identifier and is_mixed_script_identifier(cleaned):
        return None
    return cleaned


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
    if not isinstance(value, str):
        return ""
    out = []
    for ch in _plain_str(value, _MAX_TEXT_CHARS):
        if 0xD800 <= ord(ch) <= 0xDFFF:
            out.append("\ufffd")
        elif unicodedata.category(ch) in {"Zl", "Zp"}:
            out.append("\n")
        elif unicodedata.category(ch) == "Cf" and ch not in ("\u200c", "\u200d"):
            continue
        elif unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t"):
            continue
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        # dict.get bypasses a subclass get() that forges fields the
        # stored mapping does not hold.
        return dict.get(item, key)
    return getattr(item, key, None)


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
            logger.warning(
                "Skipping entity with missing/invalid fields: uuid_ok=%s name_ok=%s",
                uuid is not None, name is not None,
            )
            return None
        summary = _field(item, "summary")
        node_type = _clean_str(_field(item, "node_type"), identifier=True)
        return {
            "uuid": uuid,
            "name": name,
            "summary": _clean_text(summary),
            "node_type": node_type or "Entity",
        }
    except Exception as e:
        logger.error("Error validating entity: %s", type(e).__name__)
        raise _ValidationError(type(e).__name__) from e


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
        rel_type = _clean_str(_field(item, "relationship_type"), identifier=True)
        if source is None or target is None or rel_type is None:
            logger.warning(
                "Skipping edge with missing/invalid fields: source_ok=%s target_ok=%s type_ok=%s",
                source is not None, target is not None, rel_type is not None,
            )
            return None
        fact = _field(item, "fact")
        return {
            "source_node_uuid": source,
            "target_node_uuid": target,
            "relationship_type": rel_type,
            "fact": _clean_text(fact),
        }
    except Exception as e:
        logger.error("Error validating edge: %s", type(e).__name__)
        raise _ValidationError(type(e).__name__) from e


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
        return [], 0
    if isinstance(value, (str, bytes, dict)):
        return None, 1
    items: List[Any] = []
    try:
        # Bounded materialisation: an endless/huge provider container must
        # degrade honestly, not hang or exhaust memory in a sync loop.
        for item in value:
            if len(items) >= _MAX_ITEMS:
                return None, len(items) + 1
            items.append(item)
        return items, 0
    except Exception:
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
    try:
        raw_entities, min_dropped_entities = _as_item_list(
            getattr(results, "extracted_entities", [])
        )
    except Exception as e:  # property itself raised: extraction not established
        logger.error("Error reading extracted_entities: %s", type(e).__name__)
        raw_entities, min_dropped_entities = None, 1
    try:
        raw_edges, min_dropped_edges = _as_item_list(
            getattr(results, "extracted_edges", [])
        )
    except Exception as e:
        logger.error("Error reading extracted_edges: %s", type(e).__name__)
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
        if s_ent and s_ent["uuid"] not in seen_uuids:
            seen_uuids.add(s_ent["uuid"])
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
                s_edge["source_node_uuid"],
                s_edge["target_node_uuid"],
                s_edge["relationship_type"],
                s_edge["fact"],
            )
            if key not in seen_edges:
                seen_edges.add(key)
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
    if errored_entities or errored_edges:
        status = FILTER_DEGRADED_ERROR
    elif entities or edges:
        status = FILTER_OK
    else:
        status = FILTER_EMPTY

    if dropped_entities > 0 or dropped_edges > 0:
        logger.warning(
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
        "status": status,
    }
