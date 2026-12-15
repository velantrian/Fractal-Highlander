from __future__ import annotations

import math
import re
import unicodedata

from core.config import get_config
from core.erasure_guard import visible_node
from core.memory_import import IMPORT_GROUP_ID
from core.text_utils import is_mixed_script_identifier


_LUCENE_SPECIALS = set('+-=&|><!(){}[]^"~*?:\\/')

# Bounds: the Cypher LIMIT is at most 50, so examining more rows than this
# only serves a malformed/endless driver result. Query/text scans are
# head-bounded so a multi-megabyte value cannot stall the fast route
# before the 10k query cap / 500-char display cut applies.
MAX_QUERY_SCAN = 100_000
MAX_RECORDS_EXAMINED = 500
MAX_TEXT_SCAN = 65_536
MAX_RECEIPT_TEXT = 20_000
_MAX_ID_CHARS = 512
_BAD_ID_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def _escape_lucene(q: str) -> str:
    """User text is data, not Lucene syntax: *:* / name:secret / +term
    must not broaden or reshape the fulltext query."""
    q = "".join("\\" + ch if ch in _LUCENE_SPECIALS else ch for ch in q)
    return re.sub(r"\b(AND|OR|NOT)\b", lambda m: m.group(1).lower(), q)


def _exact_id(value) -> str | None:
    """Exact clean identity or None, mirroring core.read_receipts._clean_id:
    padded, internally-spaced, bidi/zero-width, surrogate or Cyrillic/Latin
    homoglyph variants render as an existing partition/source yet compare
    different. No silent stripping: search, receipt issue and verify must
    agree on the exact string."""
    if not isinstance(value, str) or not value or len(value) > _MAX_ID_CHARS:
        return None
    if value != value.strip() or any(ch.isspace() for ch in value):
        return None
    if any(unicodedata.category(ch) in _BAD_ID_CATEGORIES for ch in value):
        return None
    if is_mixed_script_identifier(value):
        return None
    return str(value)


async def search_knowledge(
    graphiti,
    query: str,
    *,
    limit: int = 10,
    group_id: str | None = None,
) -> list[dict]:
    items, _ = await _search_knowledge(graphiti, query, limit=limit, group_id=group_id)
    return items


async def search_knowledge_with_receipt(
    graphiti,
    query: str,
    *,
    user_id: str,
    limit: int = 10,
    group_id: str | None = None,
) -> dict:
    """Same search, plus a server-side read receipt for exactly the items delivered (core/read_receipts.py)."""
    from core.read_receipts import issue_read_receipt

    items, delivered = await _search_knowledge(graphiti, query, limit=limit, group_id=group_id)
    receipt = await issue_read_receipt(graphiti, user_id=user_id, tool="memory.search_knowledge", items=delivered)
    return {"items": items, "read_receipt": receipt}


async def _search_knowledge(graphiti, query: str, *, limit: int, group_id: str | None) -> tuple[list[dict], list[dict]]:
    """Structural knowledge search over Graphiti fulltext indexes without LLM calls.

    External imports are untrusted and therefore excluded from the default search.
    They may be inspected only through an explicit ``group_id="imports"`` request,
    and every returned item remains non-authoritative retrieval context.
    """
    # query=123 crashed on .strip(); limit="10" crashed in min(); nan/bool/
    # float limits and a list group_id reached Cypher verbatim.
    if query is None:
        return [], []
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if type(limit) is not int:
        raise TypeError("limit must be an integer")
    if group_id is not None:
        group_id = _exact_id(group_id)
        if group_id is None:
            raise ValueError("invalid group_id")
    effective_limit = max(1, min(limit, 50))
    # Head-bounded scan: a query is capped at 10k cleaned chars anyway
    # (MCP schema / HTTP route), so scanning 20M leading spaces first only
    # stalled the fast route. Text beyond the scan head is not searched.
    head = str(query[:MAX_QUERY_SCAN])
    q = "".join(
        ch if unicodedata.category(ch) not in {"Zl", "Zp"} else " "
        for ch in head
        if (ord(ch) >= 0x20 or ch in "\t\n") and unicodedata.category(ch) not in {"Cf", "Cs"}
    ).strip()[:10000]
    if not q:
        return [], []
    q = _escape_lucene(q)

    experience_group_id = get_config().memory.experience_group_id
    result = await graphiti.driver.execute_query(
        """
        CALL {
          CALL db.index.fulltext.queryNodes('node_name_and_summary', $q) YIELD node, score
          RETURN node, score, 'Entity' AS kind
          UNION
          CALL db.index.fulltext.queryNodes('episode_content', $q) YIELD node, score
          RETURN node, score, 'Episodic' AS kind
        }
        WITH node, score, kind, node AS n
        WHERE """ + visible_node("node") + """
          AND (node.group_id IS NULL OR node.group_id <> $experience_group_id)
          AND (
            $group_id = $imports_group_id
            OR node.group_id IS NULL
            OR node.group_id <> $imports_group_id
          )
          AND ($group_id IS NULL OR node.group_id = $group_id)
          AND (
            kind <> 'Episodic'
            OR NOT (coalesce(node.source_description,'') IN ['chat_user','chat_bot'])
          )
          AND (
            kind <> 'Entity'
            OR toLower(coalesce(node.name,'')) <> 'unknown'
          )
        RETURN kind,
               node.uuid AS uuid,
               node.group_id AS group_id,
               node.name AS name,
               node.summary AS summary,
               node.content AS content,
               node.source_description AS source_description,
               score
        ORDER BY score DESC
        LIMIT $limit
        """,
        q=q,
        experience_group_id=experience_group_id,
        imports_group_id=IMPORT_GROUP_ID,
        group_id=group_id,
        limit=effective_limit,
    )

    items: list[dict] = []
    delivered: list[dict] = []  # receipt-eligible subset of items, exact text
    seen_kind: dict[str, str] = {}
    delivered_uuids: set[str] = set()
    conflicts: set[str] = set()
    try:
        records = getattr(result, "records", None)
    except Exception:
        records = None
    if isinstance(records, (str, bytes, dict)) or records is None:
        records = []
    try:
        iterator = iter(records)
    except Exception:
        iterator = iter(())
    examined = 0
    while examined < MAX_RECORDS_EXAMINED:
        try:
            record = next(iterator)
        except StopIteration:
            break
        except Exception:
            break  # a driver stream dying mid-way keeps the partial result
        examined += 1
        try:
            item, receipt_entry = _row_to_item(
                record,
                requested_group_id=group_id,
                experience_group_id=experience_group_id,
                seen_kind=seen_kind,
                delivered_uuids=delivered_uuids,
                conflicts=conflicts,
            )
        except Exception:
            continue  # one malformed row must not kill the whole search
        if item is None:
            continue
        if len(items) >= effective_limit:
            continue  # driver returned more than LIMIT; conflicts above still tracked
        items.append(item)
        if receipt_entry is not None:
            delivered.append(receipt_entry)
    if conflicts:
        # One uuid living as both Entity and Episodic can never pass receipt
        # verification (total source count must be 1); showing either copy
        # would strand the receipt, so neither copy speaks.
        items = [i for i in items if i["uuid"] not in conflicts]
        delivered = [d for d in delivered if d["uuid"] not in conflicts]
    return items, delivered


def _row_to_item(record, *, requested_group_id, experience_group_id, seen_kind, delivered_uuids, conflicts):
    if not hasattr(record, "get"):
        return None, None
    kind = record.get("kind")
    uuid = _exact_id(record.get("uuid"))
    if kind not in ("Entity", "Episodic") or uuid is None:
        return None, None
    previous_kind = seen_kind.setdefault(uuid, kind)
    if previous_kind != kind:
        conflicts.add(uuid)
        return None, None
    if uuid in conflicts:
        return None, None
    # Same-kind duplicate: first delivery wins (established contract).
    if uuid in delivered_uuids:
        return None, None

    raw_group_id = record.get("group_id")
    item_group_id = _exact_id(raw_group_id) if raw_group_id is not None else None
    group_exact = raw_group_id is None or item_group_id is not None
    # Re-validate scope in Python, not only in Cypher: a row the query
    # should have excluded must not be delivered or receipted if the
    # driver/index returns it anyway.
    if item_group_id is not None and item_group_id == experience_group_id:
        return None, None
    if requested_group_id is not None:
        if item_group_id != requested_group_id:
            return None, None
    elif item_group_id == IMPORT_GROUP_ID:
        return None, None
    if kind == "Entity":
        name = record.get("name")
        if isinstance(name, str) and len(name) <= 512 and name.strip().lower() == "unknown":
            return None, None
    elif record.get("source_description") in ("chat_user", "chat_bot"):
        return None, None

    # Display text: first usable string among summary/content/name.
    # Receipt text must be exactly what core.read_receipts.delivered_text
    # recomputes at verify time (first value neither None nor ''), or the
    # issued sha can never match and the receipt is stranded. When display
    # fell through past a non-string/whitespace-only earlier field, or the
    # exact text is over the receipt cap / unencodable, the item is shown
    # without receipt coverage instead of attesting a different text.
    fields = [record.get(field) for field in ("summary", "content", "name")]
    text = next((v for v in fields if isinstance(v, str) and v[:MAX_TEXT_SCAN].strip()), None)
    if text is None:
        return None, None
    text = str(text)
    head = text[:MAX_TEXT_SCAN]
    normalized = "".join(
        c for c in head if unicodedata.category(c) not in {"Cf", "Cs"}
    ).strip()
    if not normalized:
        return None, None  # no visible text inside the bounded scan head
    if len(normalized) > 500:
        normalized = normalized[:500].rstrip() + "..."
    elif len(text) > MAX_TEXT_SCAN:
        normalized = normalized[:500].rstrip() + "..."

    score = record.get("score")
    if type(score) not in (int, float) or not math.isfinite(score):
        score = None
    item = {
        "kind": kind,
        "uuid": uuid,
        "group_id": item_group_id,
        "origin_class": "untrusted" if item_group_id == IMPORT_GROUP_ID else None,
        "authoritative": False,
        "score": score,
        "text": normalized,
    }
    delivered_uuids.add(uuid)

    receipt_entry = None
    verify_pick = next((v for v in fields if v is not None and v != ""), None)
    if (
        group_exact
        and isinstance(verify_pick, str)
        and len(text) <= MAX_RECEIPT_TEXT
        and len(verify_pick) == len(text)
        and verify_pick == text
    ):
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            pass
        else:
            receipt_entry = {
                "type": "episode" if kind == "Episodic" else "entity",
                "uuid": uuid,
                "group_id": item_group_id,
                "raw_text": text,
            }
    return item, receipt_entry
