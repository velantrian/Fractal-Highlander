"""Server-side read receipts: the verifiable link between what an MCP client was shown and what it writes back.

``memory.search_knowledge`` stores, for the items it actually delivered, one ``:FractalReadReceipt`` node: owner,
issue time and expiry, the global erasure revision, and per source its type, UUID, group and SHA-256 of the text
that was delivered (before display truncation). The client receives only the random receipt id.

A write that declares itself a retelling (``derived_from``) names the receipt and the source UUIDs. Before Graphiti is
called, and again inside the atomic finalization of every stored chunk, the server checks that the receipt exists,
belongs to this owner, has not expired, lists every named source, and that each source still exists, is visible and
still has exactly the text that was delivered. The receipt proves that the system SHOWED these sources; it does not
prove that the text the client wrote semantically uses them - the lineage it creates is therefore conservative.

Refusals (``ReadReceiptRejected.code``): bad_request, unknown_receipt, receipt_malformed (stored receipt cannot
be trusted: unparseable sources, duplicate source uuids, bad revision), receipt_not_applicable (other owner),
receipt_expired, source_not_in_receipt, source_missing, source_not_visible, source_changed.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import islice
from uuid import uuid4

from core.erasure_guard import LOCK_ERASURE_CONTROL, visible_node
from core.text_utils import is_mixed_script_identifier

RECEIPT_TTL_SECONDS = 3600
MAX_SOURCES = 50

_KIND = {"episode": "Episodic", "entity": "Entity", "Episodic": "Episodic", "Entity": "Entity"}

_MAX_ID_CHARS = 512
# Receipt text is capped at 20k by the retrieval caller; 1M here is a generous
# bound so a hostile/buggy caller or stored row cannot make sha() copy and
# hash unbounded text. Scans are bounded separately from unique caps: an
# endless stream of invalid/duplicate entries must not hang issue/verify.
MAX_TEXT_CHARS = 1_000_000
_MAX_SCANNED = 10_000
_MAX_STORED_SOURCES_CHARS = 200_000
_MAX_REVISION = 10**12


def _plain_str(value, max_chars: int) -> str | None:
    """Rebuild a str without subclass hooks, or None if not a bounded str.

    A str subclass can lie in strip()/encode()/__eq__: EncodeStr("shown")
    hashed the bytes of a different text, so the receipt attested a text the
    client was never shown. Joining iterates the real characters and yields
    an exact str; length is read via str.__len__ before any copy is made."""
    if not isinstance(value, str) or str.__len__(value) > max_chars:
        return None
    return value if type(value) is str else "".join(value)


def _clean_id(value) -> str | None:
    """Exact clean identity or None: padded, bidi/zero-width, surrogate or
    Cyrillic/Latin homoglyph variants render as an existing owner/source yet
    compare different, minting a parallel receipt partition. No silent
    stripping here: issue and verify must agree on the exact string."""
    plain = _plain_str(value, _MAX_ID_CHARS)
    if not plain or plain != plain.strip():
        return None
    if any(ch.isspace() for ch in plain):
        return None
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in plain):
        return None
    if is_mixed_script_identifier(plain):
        return None
    return plain


def _exact_revision(value) -> int | None:
    """Exact bounded int or None: an int subclass with lying __lt__ let a
    negative revision attest, and EqInt(0) == 1 faked a completed merge."""
    if type(value) is not int or not 0 <= value <= _MAX_REVISION:
        return None
    return value


def _plain_row(record) -> dict | None:
    """One driver record as an exact dict with exact-str keys, or None.

    dict(record) alone keeps subclass keys whose overridden __hash__/__eq__
    can answer a lookup for a different key; rebuilding keys as plain strs
    makes every later .get() mean what it says. Values are validated plain
    at each use site."""
    try:
        raw = dict(record)
    except Exception:
        return None
    row: dict = {}
    for key, val in raw.items():
        plain_key = _plain_str(key, 128)
        if plain_key is not None and plain_key not in row:
            row[plain_key] = val
    return row


class ReadReceiptRejected(ValueError):
    """A write cannot be linked to the read it claims to derive from; nothing was written."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


@dataclass(frozen=True)
class VerifiedReceipt:
    receipt_id: str
    revision: int
    sources: tuple[dict, ...]            # {"type","uuid","group_id","text"} as verified just now
    source_ids: tuple[str, ...] = field(default=())

    def checks(self) -> list[dict]:
        """The per-source expectations a later atomic statement re-verifies (exact current text).

        One expectation per uuid, first wins: a duplicated check would make the atomic
        ``size(...) = size($source_checks)`` guard count the same source twice.

        Sources are re-validated plain and bounded: a hand-built receipt with
        lying dicts, subclass strings or an endless sources tuple must raise
        here, not smuggle forged expectations into the atomic statement."""
        if type(self.sources) not in (tuple, list) or len(self.sources) > _MAX_SCANNED:
            raise ValueError("invalid read receipt sources")
        seen: set[str] = set()
        out = []
        for s in self.sources:
            if type(s) is not dict or set(s) != {"type", "uuid", "group_id", "text"}:
                raise ValueError("invalid read receipt source")
            uuid = _clean_id(s["uuid"])
            kind = _plain_str(s["type"], 16)
            group_id = None if s["group_id"] is None else _clean_id(s["group_id"])
            text = _plain_str(s["text"], MAX_TEXT_CHARS)
            if (uuid is None or kind not in ("Episodic", "Entity")
                    or (s["group_id"] is not None and group_id is None) or text is None):
                raise ValueError("invalid read receipt source")
            if uuid in seen:
                continue
            seen.add(uuid)
            out.append({"uuid": uuid, "type": kind, "group_id": group_id, "text": text})
        return out


def sha(text: str) -> str:
    plain = _plain_str(text, MAX_TEXT_CHARS)
    if plain is None:
        raise ValueError("sha() needs bounded str text")
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def delivered_text(summary, content, name) -> str:
    """The text search_knowledge delivers for a record: summary, else content, else name.

    Mirrors the Cypher CASE in SOURCES_STILL_HOLD exactly (first value that is neither
    NULL nor ''), so a non-string stored value is picked here too instead of silently
    falling through to the next field and disagreeing with the atomic re-check.

    Only exact scalars are rendered: a hostile object's __str__ used to raise
    (leaking its message) or allocate megabytes, an EqStr summary compared
    equal to '' and was skipped, and a list rendered as its repr. Anything
    else yields '' — its digest cannot match an issued receipt, so verify
    refuses honestly as source_changed instead of attesting a rendering."""
    for value in (summary, content, name):
        if value is None:
            continue
        if isinstance(value, str):
            plain = _plain_str(value, MAX_TEXT_CHARS)
            if plain is None:
                return ""
            if plain == "":
                continue
            return plain
        if type(value) is bool or type(value) is float:
            return str(value)
        if type(value) is int:
            return str(value) if abs(value) <= 10**18 else ""
        return ""
    return ""


async def _rows(graphiti, cypher: str, max_rows: int, **params) -> list[dict] | None:
    """Bounded plain rows, or None when the driver answer cannot be trusted:
    more rows than the statement can legitimately return, a non-mapping
    record, or a records stream that dies mid-iteration (its message is not
    leaked). An endless records stream used to be materialised whole."""
    records = (await graphiti.driver.execute_query(cypher, **params)).records
    if records is None or isinstance(records, (str, bytes, dict)):
        return None
    try:
        iterator = iter(records)
    except Exception:
        return None
    rows: list[dict] = []
    try:
        for record in islice(iterator, max_rows + 1):
            row = _plain_row(record)
            if row is None:
                return None
            rows.append(row)
    except Exception:
        return None
    if len(rows) > max_rows:
        return None
    return rows


async def issue_read_receipt(graphiti, *, user_id: str, tool: str, items: list[dict]) -> dict | None:
    """Persist what was delivered. ``items``: {"type","uuid","group_id","raw_text"}. None if nothing to attest.

    A receipt without an owner attests nothing (any empty-owner caller could present it),
    and one uuid attests one delivered text: duplicates keep the first delivery instead of
    letting a later entry silently replace what the client was shown first."""
    owner, tool_name = _clean_id(user_id), _clean_id(tool)
    if owner is None or tool_name is None:
        return None
    if not isinstance(items, (list, tuple)):
        return None
    sources: list[dict] = []
    seen: set[str] = set()
    scanned = 0
    try:
        iterator = iter(items)
    except Exception:
        return None
    # Bounded scan: an endless list subclass of invalid items used to hang
    # issue forever (the loop only stopped once 50 sources were collected).
    # Each item is snapshotted plain once — a lying dict get() used to pass
    # the type check and then crash on i["type"], and subclass strings are
    # rebuilt so the stored digest is of the text actually delivered.
    while scanned <= _MAX_SCANNED:
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception:
            return None
        scanned += 1
        if scanned > _MAX_SCANNED:
            return None
        if len(sources) >= MAX_SOURCES:
            break
        if not isinstance(item, dict):
            continue
        snap = _plain_row(item)
        if snap is None:
            continue
        kind = _plain_str(snap.get("type"), 16)
        uuid = _clean_id(snap.get("uuid"))
        raw_text = _plain_str(snap.get("raw_text"), MAX_TEXT_CHARS)
        group_raw = snap.get("group_id")
        group_id = None if group_raw is None else _clean_id(group_raw)
        if (kind not in _KIND or uuid is None or uuid in seen
                or not raw_text or (group_raw is not None and group_id is None)):
            continue
        try:
            digest = sha(raw_text)
        except (TypeError, ValueError, UnicodeEncodeError):
            continue
        seen.add(uuid)
        sources.append({"type": _KIND[kind], "uuid": uuid, "group_id": group_id, "sha256": digest})
    if not sources:
        return None
    receipt_id = uuid4().hex + uuid4().hex
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=RECEIPT_TTL_SECONDS)
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        CREATE (r:FractalReadReceipt {receipt_id:$id, user_id:$u, tool:$tool, sources:$sources,
                                      revision:coalesce(gate.revision,0), issued_at:datetime($now),
                                      expires_at:datetime($exp)})
        RETURN r.revision AS revision""", 1, id=receipt_id, u=owner, tool=tool_name, now=now.isoformat(),
        exp=expires.isoformat(), sources=json.dumps(sources, sort_keys=True))
    revision = _exact_revision(rows[0].get("revision")) if rows and len(rows) == 1 else None
    if revision is None:
        return None  # stored but unattestable: no receipt beats a forged revision
    return {"receipt_id": receipt_id, "expires_at": expires.isoformat(), "revision": revision,
            "sources": [{"type": s["type"], "uuid": s["uuid"], "group_id": s["group_id"]} for s in sources]}


async def verify_read_receipt(graphiti, *, user_id: str, receipt_id: str, source_ids: list[str],
                              _source_claim_token: str | None = None) -> VerifiedReceipt:
    owner, receipt = _clean_id(user_id), _clean_id(receipt_id)
    claim_token = None if _source_claim_token is None else _plain_str(_source_claim_token, _MAX_ID_CHARS)
    # Bounded plain scan of source_ids: a list subclass with lying __len__/
    # __iter__ used to hang verify or smuggle duplicates past the set check.
    ids: list[str] = []
    if isinstance(source_ids, list):
        try:
            for raw_id in islice(iter(source_ids), MAX_SOURCES + 1):
                clean = _clean_id(raw_id)
                if clean is None:
                    ids = []
                    break
                ids.append(clean)
        except Exception:
            ids = []
    if (owner is None or receipt is None or not ids or len(ids) > MAX_SOURCES
            or len(set(ids)) != len(ids)
            or (_source_claim_token is not None and not claim_token)):
        raise ReadReceiptRejected("bad_request", "receipt_id and a non-empty list of distinct source ids are required")
    rows = await _rows(graphiti, "MATCH (r:FractalReadReceipt {receipt_id:$id}) RETURN r.user_id AS u, r.sources AS s, "
                                 "r.revision AS rev, (r.expires_at IS NULL OR r.expires_at <= datetime()) AS expired", 1, id=receipt)
    if not rows or len(rows) != 1:
        raise ReadReceiptRejected("unknown_receipt")
    r = rows[0]
    if _clean_id(r.get("u")) != owner:
        raise ReadReceiptRejected("receipt_not_applicable", "issued to another owner")
    if type(r.get("expired")) is not bool:
        # NULL/garbage expiry used to read as "not expired" (fail-open) or
        # crash with KeyError; an untrustworthy row is malformed, period.
        raise ReadReceiptRejected("receipt_malformed", "bad expiry")
    if r["expired"]:
        raise ReadReceiptRejected("receipt_expired")
    issued = _parse_issued_sources(r.get("s"))
    revision = _exact_revision(r.get("rev"))
    if revision is None:
        raise ReadReceiptRejected("receipt_malformed", "bad revision")
    # One batched lookup per label instead of one round trip per source (50 sources
    # cost 51 queries before). Both labels are always read: a uuid living as both an
    # Episodic and an Entity can never pass SOURCES_STILL_HOLD (total count must be 1),
    # so it is refused here as missing rather than verified and stranded at write time.
    found: dict[str, list[dict]] = {}
    for label in ("Episodic", "Entity"):
        node_rows = await _rows(
                graphiti,
                f"MATCH (n:{label}) WHERE n.uuid IN $uuids RETURN n.uuid AS uuid, '{label}' AS type, "
                f"n.group_id AS g, n.summary AS s, n.content AS c, n.name AS name, "
                f"({visible_node('n', source_claim=True)}) AS visible",
                1000, uuids=list(ids), source_claim_token=claim_token)
        if node_rows is None:
            raise ReadReceiptRejected("source_missing", "unbounded or malformed source rows")
        for node in node_rows:
            node_uuid = _clean_id(node.get("uuid"))
            if node_uuid is not None:
                found.setdefault(node_uuid, []).append(node)
    verified = []
    for uuid in ids:
        src = issued.get(uuid)
        if src is None:
            raise ReadReceiptRejected("source_not_in_receipt", uuid)
        nodes = found.get(uuid, [])
        node_group = None if not nodes or nodes[0].get("g") is None else _clean_id(nodes[0].get("g"))
        if (len(nodes) != 1 or _plain_str(nodes[0].get("type"), 16) != src["type"]
                or node_group != src["group_id"]
                or (nodes[0].get("g") is not None and node_group is None)):
            raise ReadReceiptRejected("source_missing", uuid)
        if nodes[0].get("visible") is not True:
            raise ReadReceiptRejected("source_not_visible", uuid)
        text = delivered_text(nodes[0].get("s"), nodes[0].get("c"), nodes[0].get("name"))
        try:
            digest = sha(text)
        except (TypeError, ValueError, UnicodeEncodeError):
            raise ReadReceiptRejected("source_changed", uuid) from None
        if digest != src["sha256"]:
            raise ReadReceiptRejected("source_changed", uuid)
        verified.append({"type": src["type"], "uuid": uuid, "group_id": src["group_id"], "text": text})
    return VerifiedReceipt(receipt, revision, tuple(verified), tuple(ids))


def _parse_issued_sources(raw) -> dict[str, dict]:
    """The stored source list, strictly: anything unparseable or ambiguous is a refusal,
    never a raw JSON/Type/Key error escaping to the write boundary."""
    # Size cap before parsing (a multi-MB padded entry used to be parsed
    # whole), duplicate JSON keys refused instead of last-wins silently
    # rewriting the attested type, and entries carry exactly the issued
    # fields — extra padding is not part of any receipt we issued.
    plain_raw = _plain_str(raw, _MAX_STORED_SOURCES_CHARS)

    def _no_dup_keys(pairs):
        obj = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = val
        return obj

    try:
        parsed = json.loads(plain_raw, object_pairs_hook=_no_dup_keys) if plain_raw is not None else None
    except (ValueError, RecursionError):
        parsed = None
    if not isinstance(parsed, list) or len(parsed) > MAX_SOURCES:
        raise ReadReceiptRejected("receipt_malformed", "sources are not a bounded list")
    issued: dict[str, dict] = {}
    for s in parsed:
        if not isinstance(s, dict) or set(s) != {"type", "uuid", "group_id", "sha256"}:
            raise ReadReceiptRejected("receipt_malformed", "bad source entry")
        uuid = _clean_id(s.get("uuid"))
        group_id = None if s.get("group_id") is None else _clean_id(s.get("group_id"))
        digest = _plain_str(s.get("sha256"), 64)
        if (s.get("type") not in ("Episodic", "Entity") or uuid is None
                or (s.get("group_id") is not None and group_id is None)
                or digest is None or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ReadReceiptRejected("receipt_malformed", "bad source entry")
        if uuid in issued:
            raise ReadReceiptRejected("receipt_malformed", "duplicate source uuid")
        issued[uuid] = {"type": s["type"], "uuid": uuid, "group_id": group_id, "sha256": digest}
    return issued


# Cypher fragment used by atomic statements: every source still exists once, is visible and has the verified text.
SOURCES_STILL_HOLD = """
    ($source_receipt_id IS NULL AND size($source_checks) = 0) OR (
      $source_receipt_id IS NOT NULL AND size($source_checks) > 0
      AND COUNT { MATCH (:FractalReadReceipt {receipt_id:$source_receipt_id}) } = 1
      AND EXISTS { MATCH (fz_rr:FractalReadReceipt {receipt_id:$source_receipt_id})
                   WHERE fz_rr.user_id=$source_receipt_user AND fz_rr.expires_at > datetime() }
      AND size([chk IN $source_checks WHERE
        COUNT { MATCH (fz_s) WHERE fz_s.uuid = chk.uuid AND fz_s.group_id = chk.group_id
                  AND ((chk.type='Episodic' AND fz_s:Episodic) OR (chk.type='Entity' AND fz_s:Entity))
                  AND """ + visible_node("fz_s", source_claim=True) + """ AND
                  (CASE WHEN coalesce(fz_s.summary,'') <> '' THEN fz_s.summary
                        WHEN coalesce(fz_s.content,'') <> '' THEN fz_s.content
                        ELSE coalesce(fz_s.name,'') END) = chk.text } = 1
        AND COUNT { MATCH (fz_s2) WHERE fz_s2.uuid = chk.uuid AND (fz_s2:Episodic OR fz_s2:Entity) } = 1
    ]) = size($source_checks))
"""


async def merge_lineage_into_existing(graphiti, *, group_id: str, fingerprint: str, content: str,
                                      receipt: VerifiedReceipt, user_id: str) -> bool:
    """A repeat or deduplicated derived write: the already stored derived episode keeps and extends its links.

    Only an existing episode that is itself ``agent_derived`` takes the sources (monotonic union, same exact content,
    sources re-verified in the same statement). An owner-authored episode with the same text is an independent source
    and is left untouched.

    The receipt is re-validated here, not trusted: a hand-built/forged
    VerifiedReceipt (or a subclass overriding checks()) must not attach
    lineage, and EqInt(0) == 1 used to report a merge that never happened."""
    owner, group, fp = _clean_id(user_id), _clean_id(group_id), _clean_id(fingerprint)
    plain_content = _plain_str(content, MAX_TEXT_CHARS)
    if (owner is None or group is None or fp is None or plain_content is None
            or not isinstance(receipt, VerifiedReceipt)):
        return False
    receipt_id = _clean_id(receipt.receipt_id)
    if receipt_id is None or _exact_revision(receipt.revision) is None:
        return False
    if type(receipt.source_ids) not in (tuple, list) or len(receipt.source_ids) > _MAX_SCANNED:
        return False
    ids: list[str] = []
    for raw_id in receipt.source_ids:
        clean = _clean_id(raw_id)
        if clean is None:
            return False
        if clean not in ids:
            ids.append(clean)
    if not ids or len(ids) > MAX_SOURCES:
        return False
    try:
        checks = VerifiedReceipt.checks(receipt)  # unbound: no subclass override
    except ValueError:
        return False
    if [c["uuid"] for c in checks] != ids:
        return False
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        MATCH (e:Episodic {group_id:$g, fingerprint:$fp})
        WHERE e.origin_class = 'agent_derived' AND e.content = $content
          AND EXISTS { MATCH (e)-[:STORED_FOR]->(:User {user_id:$owner}) }
          AND """ + visible_node("e") + """ AND (""" + SOURCES_STILL_HOLD + """)
        WITH collect(e) AS matches WHERE size(matches)=1
        WITH matches[0] AS e
        SET e.recall_source_ids = [x IN coalesce(e.recall_source_ids,[]) WHERE NOT x IN $ids] + $ids,
            e.recall_derived = true
        RETURN count(e) AS n""", 1, g=group, fp=fp, content=plain_content,
        ids=ids,
        source_checks=checks, source_receipt_id=receipt_id,
        source_receipt_user=owner, source_claim_token=None, owner=owner)
    n = rows[0].get("n") if rows and len(rows) == 1 else None
    return type(n) is int and n == 1
