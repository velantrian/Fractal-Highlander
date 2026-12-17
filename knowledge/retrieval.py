from __future__ import annotations

import math
import re
import sys
import unicodedata

from core.config import get_config
from core.driver_bounds import bounded_await
from core.erasure_guard import visible_node
from core.memory_import import IMPORT_GROUP_ID
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    is_mixed_script_identifier, MC_VIRAMA_GLYPHS,
)


_LUCENE_SPECIALS = set('+-=&|><!(){}[]^"~*?:\\/')


def _real_isinstance(value, types) -> bool:
    """isinstance without consulting a hostile __class__ property:
    a raising __class__ leaked its secret verbatim through every
    gate below, and a spoofed __class__ == str/dict crashed the
    unbound base-class reads with a raw descriptor TypeError
    (probed 2026-12-17). Classification by real type only; honest
    subclasses still pass and are read via the base class."""
    return issubclass(type(value), types)

# Bounds: the Cypher LIMIT is at most 50, so examining more rows than this
# only serves a malformed/endless driver result. Query/text scans are
# head-bounded so a multi-megabyte value cannot stall the fast route
# before the 10k query cap / 500-char display cut applies.
MAX_QUERY_SCAN = 100_000
MAX_RECORDS_EXAMINED = 500
MAX_TEXT_SCAN = 65_536
MAX_RECEIPT_TEXT = 20_000
_MAX_ID_CHARS = 512
_BAD_ID_CATEGORIES = {"Cc", "Cf", "Cn", "Co", "Cs", "Mn", "Me", "Zl", "Zp"}
# Blank glyphs Unicode classes as letters/symbols, and Mc viramas that
# render as nothing alone: "u-1" + U+115F/U+A9C0 minted an invisible
# twin uuid/group, "unknown" + U+115F slipped the Unknown filter, and
# a blank-only summary was delivered (and receipted) as knowledge.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_DRIVER_TIMEOUT = 180
_HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0445": "x", "\u0443": "y", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u04bb": "h", "\u043a": "k",
    "\u043c": "m", "\u0442": "t", "\u0432": "b", "\u043d": "h",
    "\u03bf": "o", "\u03b1": "a", "\u03b5": "e", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03c1": "p", "\u03c4": "t",
    "\u03c7": "x", "\u03c5": "u",
})


def _is_invisible(ch: str) -> bool:
    """Format chars Unicode does not class as Cf: variation selectors,
    combining grapheme joiner, Hangul/braille blanks, private-use and
    noncharacters. They render as nothing yet mint twin identities.
    Unassigned Cn joined 2026-12-16: U+2065 inside "imp<2065>orts" /
    "chat<2065>_user" / "unk<2065>nown" folded to nothing the scope
    filters recognised, so the protected rows were delivered as plain
    knowledge (L1/L3 already gate Cn; this module did not)."""
    o = ord(ch)
    return (
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or 0xFE00 <= o <= 0xFE0F
        or 0xE0100 <= o <= 0xE01EF
        or unicodedata.category(ch) in ("Co", "Me", "Cn")
        or 0xFDD0 <= o <= 0xFDEF
        or (o & 0xFFFE) == 0xFFFE
    )


# ASCII fast path for _inert/_fold: the only ASCII chars either
# transform touches are Cc (space-ified by _inert, removed by _fold).
_ASCII_CC_SPACE = {cp: " " for cp in (*range(0x20), 0x7F)}
_ASCII_CC_DROP = {cp: None for cp in (*range(0x20), 0x7F)}
_ASCII_VISIBLE_RE = re.compile(r"[A-Za-z0-9]")
_WORD_RE = re.compile(r"\S+")


def _inert(text: str) -> str:
    """Display/query text with no terminal or line forging left in it,
    mirroring L1 _inert: ANSI/BEL/DEL/NEL (Cc), Zl/Zp and Cn/Co/blank
    glyphs become a space so words they separated stay separated;
    format/combining twins (Cf/Cs, VS, Me, format-Mn, Mc viramas) drop
    outright, gluing the letters they rode on ("a<ZWSP>b" -> "ab").

    Translate table built from the value's unique chars only, so the
    scan runs at C speed: the per-char Python loop cost ~25 ms per
    65k field, and 50 rows of phantom 65k fields stalled the fast
    route ~5 s (500 examined rows ~60 s; probed 2026-12-16)."""
    if type(text) is not str:
        text = str.__getitem__(text, slice(None))
    if text.isascii():
        return text.translate(_ASCII_CC_SPACE)
    # Repeated-char field (blank-glyph phantom): set() would hash
    # every char; one char decides the whole mapping.
    uniques = {text[0]} if text and text == text[0] * len(text) else set(text)
    table = {}
    for ch in uniques:
        if (ch in _MC_VIRAMAS or ch in _FORMAT_MN
                or unicodedata.category(ch) in ("Cf", "Cs", "Me")
                or "\ufe00" <= ch <= "\ufe0f"
                or "\U000e0100" <= ch <= "\U000e01ef"):
            table[ord(ch)] = None
        elif (ch in _BLANK_GLYPHS
                or unicodedata.category(ch) in ("Cc", "Zl", "Zp", "Cn", "Co")):
            table[ord(ch)] = " "
    return text.translate(table) if table else text


def _has_visible_base(value: str) -> bool:
    """A nameable base: letter/digit/other-symbol (emoji, star), blank
    glyphs excluded. Punctuation/math/currency-only ("...", "---",
    "...|...", "$") attested a phantom query, item text and uuid/group
    no reader can name; the old query check counted P as visible.
    Order-free, so unique chars only (C-speed set/regex scan)."""
    if type(value) is not str:
        value = str.__getitem__(value, slice(None))
    if value.isascii():
        return _ASCII_VISIBLE_RE.search(value) is not None
    uniques = {value[0]} if value and value == value[0] * len(value) else set(value)
    return any(
        ch not in _BLANK_GLYPHS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in uniques
    )


def _plain_head(value, cap: int) -> str | None:
    """Plain-str head of a (possibly lying) str subclass, bounded: a
    subclass __len__/__eq__/strip must not attest a different string
    than the one stored. Base-class slicing reads the real buffer."""
    if not _real_isinstance(value, str):
        return None
    return str.__getitem__(value, slice(0, cap + 1))


# Returned when the folded core is provably longer than the cap: a
# sentinel that equals no protected label, instead of None, which
# callers read as "not protected" -- that was the fail-open: padding
# a protected label past the cap ("chat_user" + 600 spaces) made the
# fold return None and the chat transcript was delivered as knowledge.
_FOLD_OVERLONG = "\x00overlong"
# Invisible padding removed at C speed before the cap is applied, so
# whitespace/format padding of any length cannot hide a short core.
_INVISIBLE_TABLE = {ord(ch): None for ch in _BLANK_GLYPHS | _FORMAT_MN | _MC_VIRAMAS}
_INVISIBLE_TABLE.update({cp: None for cp in
                         list(range(0x200B, 0x2010)) + list(range(0x202A, 0x202F))
                         + list(range(0x2060, 0x2065)) + list(range(0xFE00, 0xFE10))
                         + [0x00AD, 0x061C, 0x180E, 0xFEFF]})


def _fold_core_small(value: str, cap: int) -> str | None:
    """Stripped core (<= cap) or None when provably overlong.
    Base-class strip/translate read the stored characters of a str
    subclass and run at C speed over arbitrary padding."""
    core = str.strip(value)
    if str.__len__(core) > cap:
        core = str.strip(str.translate(core, _INVISIBLE_TABLE))
        if str.__len__(core) > cap:
            # Cn/Cc/Zl/Zp padding has no enumerable translate table
            # (Cn alone is ~800k codepoints); build one from the
            # value's unique chars only, so padding of any length
            # still cannot hide a short protected core past the cap.
            table = {
                ord(ch): None for ch in set(core)
                if unicodedata.category(ch)
                in ("Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co", "Me")
                or _is_invisible(ch)
            }
            if table:
                core = str.strip(str.translate(core, table))
            if str.__len__(core) > cap:
                return None
    return core


_INVISIBLE_CHARS = frozenset(chr(cp) for cp in _INVISIBLE_TABLE)


def _fold_removable(ch: str) -> bool:
    return (ch in _INVISIBLE_CHARS
            or unicodedata.category(ch)
            in ("Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co", "Me")
            or _is_invisible(ch))


def _fold_core_bounded(value: str, cap: int) -> str | None:
    """Same stripped core as _fold_core_small for oversized values,
    scanned in chunks: removable chars (Cc/Cf/Cs/Zl/Zp/Cn/Co/Me,
    invisible/format/blank glyphs) drop per chunk via a unique-char
    translate table, leading/trailing whitespace never materialises,
    and the scan stops once the core span exceeds cap. A short
    protected core buried in padding of any length is still found,
    so this never fails open where the small path would not."""
    buf: list[str] = []
    buf_len = 0
    pending_ws = 0
    started = False
    total = str.__len__(value)
    for start in range(0, total, 65_536):
        chunk = str.__getitem__(value, slice(start, start + 65_536))
        if chunk.isascii():
            piece = chunk.translate(_ASCII_CC_DROP)
        elif chunk == chunk[0] * len(chunk):
            # Repeated padding char: set(chunk) hashes every char
            # (~6 ms per 64k non-ASCII chunk); one char decides.
            piece = "" if _fold_removable(chunk[0]) else chunk
        else:
            table = {
                ord(ch): None for ch in set(chunk)
                if _fold_removable(ch)
            }
            piece = chunk.translate(table) if table else chunk
        if not started:
            piece = piece.lstrip()
            if not piece:
                continue
            started = True
        core_piece = piece.rstrip()
        if not core_piece:
            pending_ws += len(piece)
            continue
        if buf_len + pending_ws + len(core_piece) > cap:
            return None
        if pending_ws:
            buf.append(" " * pending_ws)
            buf_len += pending_ws
            pending_ws = 0
        buf.append(core_piece)
        buf_len += len(core_piece)
        pending_ws = len(piece) - len(core_piece)
    return "".join(buf)


def _fold(value, cap: int = 512) -> str | None:
    """Comparison fold for protected labels: NFKC, invisible/format
    stripped, casefolded, whitespace-trimmed. 'imports' + VS, fullwidth
    or a Cyrillic homoglyph folds to the protected label it imitates.

    The check runs on the full value: padding is stripped before the
    cap applies, and a core still over the cap yields _FOLD_OVERLONG
    (equal to no protected label), never a fail-open None.
    """
    if not _real_isinstance(value, str):
        return None
    if str.__len__(value) > 4096:
        # Oversized label field (name/source/group of a hostile row):
        # the whole-value strip/translate/set copies below cost
        # ~2.6 s on 10M Cn padding and ~0.8 s on 5M combining marks,
        # per row (probed 2026-12-16). Chunked scan, same removals
        # and same cap, exits as soon as the stripped core is
        # provably overlong; padding-only chunks are dropped at C
        # speed without materialising the value.
        core = _fold_core_bounded(value, cap)
        if core is None:
            return _FOLD_OVERLONG
    else:
        core = _fold_core_small(value, cap)
        if core is None:
            return _FOLD_OVERLONG
    plain = str.__getitem__(core, slice(None))
    # Cyrillic/Greek homoglyphs NFKC leaves alone (imp\u043erts).
    folded = unicodedata.normalize("NFKC", plain)
    folded = str.casefold(folded).translate(_HOMOGLYPHS)
    folded = "".join(
        ch for ch in folded
        if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        and not _is_invisible(ch)
    )
    folded = folded.strip()
    return folded if len(folded) <= cap else _FOLD_OVERLONG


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
    plain = _plain_head(value, _MAX_ID_CHARS)
    if plain is None or not plain or len(plain) > _MAX_ID_CHARS:
        return None
    if plain != plain.strip() or any(ch.isspace() for ch in plain):
        return None
    if any(unicodedata.category(ch) in _BAD_ID_CATEGORIES or _is_invisible(ch) for ch in plain):
        return None
    if not _has_visible_base(plain):
        return None
    # NFD/NFKC twins render as an existing id yet compare different.
    if unicodedata.normalize("NFC", plain) != plain:
        return None
    if unicodedata.normalize("NFKC", plain) != plain:
        return None
    if is_mixed_script_identifier(plain):
        return None
    # Separator twins (central registries): this guard consulted only
    # IDENTIFIER_SEPARATOR_LOOKALIKES, so "velan\u2010x"/"velan\u201ax"
    # minted a parallel partition/source beside honest "velan-x"/
    # "velan,x", and 112 further twins from the colon / pipe-backslash
    # / dot / path-bracket registries minted parallel uuid/group_ids
    # that dedupe._clean_id refused (probed 2026-12-16 19:11 CET).
    # Refuse every registry, never fold onto the stored scope; dot
    # twins via the predicate so native-context orthography ("l·l")
    # stays legal. Honest ASCII / \ [ ] refused too, mirroring
    # read_receipts._clean_id and dedupe: no writer path can mint an
    # id containing them, so accepting one only attested a partition
    # that cannot exist (and could forge a path / "[id]" header).
    # Honest : | . - _ ' " , stay legal. Box/block separator shapes
    # (MODEL_SEPARATOR_BOX_LOOKALIKES, 170 glyphs) were the remaining
    # unconsulted registry: dedupe refused 170/170 while this guard
    # accepted 166/170 raw (probed 2026-12-16 ~19:21 CET); no writer
    # mints a BOX id, so refusing them closes the same asymmetry.
    if any(ch in "/\\[]"
           or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           or ch in IDENTIFIER_COLON_LOOKALIKES
           or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
           or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
           or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
           for ch in plain):
        return None
    if has_identifier_dot_lookalike(plain):
        return None
    return plain


_RECORD_FIELDS = ("kind", "uuid", "group_id", "name", "summary",
                  "content", "source_description", "score")
_MAX_RECORD_KEYS = 10_000


def _snapshot_record(record) -> dict | None:
    """Exact plain dict of the known fields, read from storage once.

    A dict subclass get() invented a whole row (and mutated name after
    the Unknown filter read it), and a duck-typed .get object attested
    rows it never held. Dict storage is read through the base class
    with exact-str keys only; the one legitimate non-dict row, the
    live neo4j Record, is recognised by exact type identity (a forged
    __module__ = "neo4j.evil" is not the driver's class) and converted
    by its own data(). Anything else is a malformed row.
    """
    if _real_isinstance(record, dict):
        source = record
    else:
        module = sys.modules.get("neo4j._data")
        record_type = getattr(module, "Record", None) if module else None
        if record_type is None or type(record) is not record_type:
            return None
        try:
            source = record.data()
        except Exception:
            return None
        if type(source) is not dict:
            return None
    snapshot = {}
    scanned = 0
    for key, value in dict.items(source):
        scanned += 1
        if scanned > _MAX_RECORD_KEYS:
            return None
        if type(key) is str and key in _RECORD_FIELDS:
            snapshot[key] = value
    return snapshot


async def search_knowledge(
    graphiti,
    query: str,
    *,
    limit: int = 10,
    group_id: str | None = None,
) -> list[dict]:
    # Bare-list contract: it cannot carry the completeness signal, so
    # callers who must know whether the scan was whole use
    # search_knowledge_with_receipt (its "complete" flag).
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

    items, delivered, complete = await _search_knowledge_status(
        graphiti, query, limit=limit, group_id=group_id)
    receipt = await issue_read_receipt(graphiti, user_id=user_id, tool="memory.search_knowledge", items=delivered)
    # "complete" is additive: False means the driver stream was
    # malformed, died mid-way, or held rows past the examined cap, so
    # an unseen uuid conflict may exist beyond what was examined.
    return {"items": items, "read_receipt": receipt, "complete": complete}


async def _search_knowledge(graphiti, query: str, *, limit: int, group_id: str | None) -> tuple[list[dict], list[dict]]:
    items, delivered, _complete = await _search_knowledge_status(
        graphiti, query, limit=limit, group_id=group_id)
    return items, delivered


async def _search_knowledge_status(graphiti, query: str, *, limit: int, group_id: str | None) -> tuple[list[dict], list[dict], bool]:
    """Structural knowledge search over Graphiti fulltext indexes without LLM calls.

    External imports are untrusted and therefore excluded from the default search.
    They may be inspected only through an explicit ``group_id="imports"`` request,
    and every returned item remains non-authoritative retrieval context.
    """
    # query=123 crashed on .strip(); limit="10" crashed in min(); nan/bool/
    # float limits and a list group_id reached Cypher verbatim.
    if query is None:
        return [], [], True
    if not _real_isinstance(query, str):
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
    # Base-class slice of the stored characters: a str subclass
    # __getitem__ substituted a forged query ("forged query terms")
    # for the one typed, and a multi-megabyte subclass was scanned
    # whole despite the head cap. _inert also keeps DEL/NEL/Cn out of
    # the Lucene query, where Cc previously rode through.
    head = str.__getitem__(query, slice(0, MAX_QUERY_SCAN))
    q = " ".join(_inert(head).split())[:10000]
    # A query of only combining/invisible marks has no visible term:
    # issuing it would attest a search the user never typed.
    if not q or not _has_visible_base(q):
        return [], [], True
    q = _escape_lucene(q)

    experience_group_id = get_config().memory.experience_group_id
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested FORGED rows as search
    # results after the budget, a swallowing loop held the caller
    # 5x past it, and a driver-raised TimeoutError leaked its raw
    # message masquerading as budget expiry. Only a real expiry
    # is TimeoutError here; the abandoned reply is never attested.
    result = await bounded_await(graphiti.driver.execute_query(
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
    ), _DRIVER_TIMEOUT)

    items: list[dict] = []
    delivered: list[dict] = []  # receipt-eligible subset of items, exact text
    seen_identity: dict[str, tuple] = {}
    seen_uuids: set[str] = set()
    conflicts: set[str] = set()
    complete = True
    try:
        records = getattr(result, "records", None)
    except Exception:
        records = None
    if _real_isinstance(records, (str, bytes, dict)) or records is None:
        records = []
        complete = False  # malformed driver result is not "no rows"
    try:
        # Base-class iterators: a list/tuple/set subclass __iter__
        # invented a row that was never in its storage. Plain
        # generators keep the trusted-iterator behaviour.
        if _real_isinstance(records, list):
            iterator = list.__iter__(records)
        elif _real_isinstance(records, tuple):
            iterator = tuple.__iter__(records)
        elif _real_isinstance(records, (set, frozenset)):
            iterator = set.__iter__(records)
        else:
            iterator = iter(records)
    except Exception:
        iterator = iter(())
        complete = False
    examined = 0
    while examined < MAX_RECORDS_EXAMINED:
        try:
            record = next(iterator)
        except StopIteration:
            break
        except Exception:
            # A driver stream dying mid-way keeps the partial result,
            # named incomplete instead of reading as the whole scan.
            complete = False
            break
        examined += 1
        try:
            item, receipt_entry = _row_to_item(
                record,
                requested_group_id=group_id,
                experience_group_id=experience_group_id,
                seen_identity=seen_identity,
                seen_uuids=seen_uuids,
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
    if examined >= MAX_RECORDS_EXAMINED:
        # One probe row past the cap: a uuid conflict beyond it was
        # invisible and the bare list read as a complete scan. The
        # Cypher LIMIT is at most 50, so rows past the cap already
        # mean a malformed driver; name the scan incomplete.
        try:
            next(iterator)
            complete = False
        except StopIteration:
            pass
        except Exception:
            complete = False
    if conflicts:
        # One uuid living under two identities (kind and/or group) can
        # never pass receipt verification (total source count must be
        # 1); showing either copy would strand the receipt and let
        # row order decide which namespace speaks, so neither does.
        items = [i for i in items if i["uuid"] not in conflicts]
        delivered = [d for d in delivered if d["uuid"] not in conflicts]
    return items, delivered, complete


def _row_to_item(record, *, requested_group_id, experience_group_id, seen_identity, seen_uuids, conflicts):
    # Snapshot once from storage: every check below reads the same
    # values the delivery is built from, so a mutable/hooked record
    # cannot pass a filter as one row and deliver as another.
    record = _snapshot_record(record)
    if record is None:
        return None, None
    kind = _plain_head(record.get("kind"), 32)
    uuid = _exact_id(record.get("uuid"))
    if kind not in ("Entity", "Episodic") or uuid is None:
        return None, None
    raw_group_id = record.get("group_id")
    item_group_id = _exact_id(raw_group_id) if raw_group_id is not None else None
    # Identity is (kind, group): the same uuid under two groups or
    # two kinds is a conflict that silences both copies, whichever
    # row came first and whichever copy would have been excluded.
    # Registering identity before every exclusion below is what makes
    # the outcome order-independent. A dirty group is its own
    # identity component, distinct from the clean group it imitates.
    if raw_group_id is None:
        group_key = None
    elif item_group_id is not None:
        group_key = item_group_id
    else:
        group_key = ("dirty", _fold(raw_group_id))
    identity = (kind, group_key)
    previous = seen_identity.setdefault(uuid, identity)
    if previous != identity:
        conflicts.add(uuid)
        return None, None
    if uuid in conflicts:
        return None, None
    # Same-identity duplicate: the first row decides (delivered or
    # excluded); a second copy must not resurrect an excluded uuid.
    if uuid in seen_uuids:
        return None, None
    seen_uuids.add(uuid)
    group_exact = raw_group_id is None or item_group_id is not None
    # Re-validate scope in Python, not only in Cypher: a row the query
    # should have excluded must not be delivered or receipted if the
    # driver/index returns it anyway.
    if item_group_id is not None and item_group_id == experience_group_id:
        return None, None
    # A dirty group renders as None (established contract) — but a twin
    # of a protected partition (imports/experience + VS/fullwidth/
    # homoglyph) must not slip into the default search as null-group.
    folded_group = _fold(raw_group_id) if raw_group_id is not None else None
    # Dirty group only: an exact group is scope-checked below as
    # itself, and comparing the plain id to a str subclass raw value
    # would let its __eq__ vote on whether this gate runs at all.
    if folded_group is not None and item_group_id is None:
        if folded_group == _fold(experience_group_id):
            return None, None
        if folded_group == _fold(IMPORT_GROUP_ID) and requested_group_id != IMPORT_GROUP_ID:
            return None, None
    if requested_group_id is not None:
        if item_group_id != requested_group_id:
            return None, None
    elif item_group_id == IMPORT_GROUP_ID:
        return None, None
    if kind == "Entity":
        if _fold(record.get("name")) == "unknown":
            return None, None
    elif _fold(record.get("source_description")) in ("chat_user", "chat_bot"):
        return None, None

    # Display text: first usable string among summary/content/name.
    # Receipt text must be exactly what core.read_receipts.delivered_text
    # recomputes at verify time (first value neither None nor ''), or the
    # issued sha can never match and the receipt is stranded. When display
    # fell through past a non-string/whitespace-only earlier field, or the
    # exact text is over the receipt cap / unencodable, the item is shown
    # without receipt coverage instead of attesting a different text.
    fields = [record.get(field) for field in ("summary", "content", "name")]

    def _normalized_head(value) -> str:
        # _plain_head(cap) returns cap+1 chars; ask for exactly the
        # scan head so no second 65k copy follows.
        plain = _plain_head(value, MAX_TEXT_SCAN - 1)
        if plain is None:
            return ""
        # Phantom field: no visible base survives _inert either
        # (dropped/space-ified categories hold no L/N/So), so skip
        # normalising 65k of dots per field per row. Display needs
        # only the first 501 normalized chars (500 + truncation
        # witness), so join words until that bound, not the whole
        # 65k head.
        if not _has_visible_base(plain):
            return ""
        # Inert, one line: ANSI/BEL/newline/Zl in a summary forged
        # terminal output and extra log lines verbatim in item.text.
        inerted = _inert(plain)
        parts: list[str] = []
        total = 0
        for match in _WORD_RE.finditer(inerted):
            start, end = match.span()
            take = min(end - start, 501 - total)
            parts.append(inerted[start:start + take])
            total += take
            if total > 500:
                break
            total += 1  # the joining space, if another word follows
        return " ".join(parts)

    # First field with a visible base in its bounded head: a phantom
    # summary ("...", blank glyphs) must neither be delivered/receipted
    # as knowledge nor hide a real content/name behind it (receipt then
    # stays uncovered, per the verify-pick rule below).
    # _normalized_head returns "" exactly when the bounded head has
    # no visible base; its 501-char display head may itself look
    # phantom (60000 dots before a real tail), so emptiness, not a
    # second visible check on the truncated head, is the pick test.
    picked = next(
        ((v, n) for v in fields
         if (n := _normalized_head(v))),
        None,
    )
    if picked is None:
        return None, None
    text, normalized = picked
    # Length before any copy: a 50M summary subclass was rebuilt whole
    # (50MB peak) although display/receipt caps are 500/20k. The exact
    # text is materialised plain only inside the receipt cap below.
    text_len = str.__len__(text)
    if len(normalized) > 500:
        normalized = normalized[:500].rstrip() + "..."
    elif text_len > MAX_TEXT_SCAN:
        normalized = normalized[:500].rstrip() + "..."

    score = record.get("score")
    if type(score) is int:
        if score.bit_length() > 1024:
            score = None
    elif type(score) is float:
        if not math.isfinite(score):
            score = None
    else:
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
    receipt_entry = None
    verify_pick = next(
        (v for v in fields if v is not None and not (_real_isinstance(v, str) and _plain_head(v, 0) == "")),
        None,
    )
    plain_pick = _plain_head(verify_pick, MAX_RECEIPT_TEXT) if _real_isinstance(verify_pick, str) else None
    plain_text = (
        str.__getitem__(text, slice(None))
        if text_len <= MAX_RECEIPT_TEXT else None
    )
    if (
        group_exact
        and plain_pick is not None
        and plain_text is not None
        and plain_pick == plain_text
    ):
        try:
            plain_text.encode("utf-8")
        except UnicodeEncodeError:
            pass
        else:
            receipt_entry = {
                "type": "episode" if kind == "Episodic" else "entity",
                "uuid": uuid,
                "group_id": item_group_id,
                "raw_text": plain_text,
            }
    return item, receipt_entry
