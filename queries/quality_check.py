import asyncio
import sys
import unicodedata
from collections import defaultdict

from core import get_graphiti_client
from core.access_gate import _identity_key
from core.driver_bounds import bounded_await
from core.erasure_guard import blocked_node, visible_edge
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MC_VIRAMA_GLYPHS,
    has_identifier_dot_lookalike,
    is_mixed_script_identifier,
    safe_type_name,
    safe_stderr_print,
)


MAX_COUNT = 10**15
MAX_RECORDS = 100_000
MAX_LABELS = 64
MAX_LABEL_CHARS = 200
# Raw cap before strip: a multi-megabyte padding shell around a short
# label is refused, not scanned; small honest padding still works.
MAX_RAW_LABEL_CHARS = 1024
MAX_BREAKDOWN_TYPES = 4096
QUERY_TIMEOUT_SECONDS = 30
_UNKNOWN_KEY = _identity_key("unknown")

# Glyphs that render as blank but are not whitespace (braille blank,
# Hangul/Khmer fillers, object replacement, combining grapheme joiner):
# category checks alone miss them (So/Lo/Mn), so "Person" + U+2800 minted
# a parallel breakdown type beside the honest one, a blank-only label
# attested a type nobody can see, and "Unknown" + U+2800 slipped past the
# reserved-key check below. Same set as the sibling modules; U+3164 and
# U+FFA0 fold to U+1160 under NFKC, so checking the normalized form
# covers every spelling.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


# Mc viramas / musical stems render as nothing after a base letter, so
# "Person" + U+A9C0 minted an invisible twin breakdown type beside the
# honest one. Same set the sibling modules refuse; visible Mc vowel
# signs (e.g. Devanagari U+093E) stay legitimate.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# Separator twins (dash/dot/apostrophe/slash/colon/backslash/pipe
# look-alikes, central registries) render as the honest ASCII
# separator while comparing different: "Person\u2010x" minted a
# parallel breakdown type beside "Person-x". Honest ASCII -._/:\\|
# stay legal.
_SEPARATOR_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
)


def _has_visible_base(text: str) -> bool:
    """A label needs a letter/number/other-symbol base: punctuation- or
    currency-only labels ("...", "---", "$") attested a phantom node
    type nobody can identify. Blank glyphs never count, despite their
    Lo/So categories."""
    return any(
        ch not in _BLANK_GLYPHS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _clean_count(value) -> int | None:
    if type(value) is not int or value < 0 or value > MAX_COUNT:
        return None
    return value


def _record_list(value) -> tuple[list, int]:
    """Only a real record list is trusted: a bare string/dict/int/generator
    used to crash iteration or be walked character/key by character, and a
    list subclass with lying __len__/__getitem__ forged whole rows."""
    if value is None:
        # A missing records attribute is not an empty graph: attesting
        # total 0 / malformed 0 for it would certify a result never read.
        return [], 1
    if type(value) not in (list, tuple):
        return [], 1
    excess = max(0, len(value) - MAX_RECORDS)
    return list(value[:MAX_RECORDS]), excess


def _record_field(record, key):
    """Read one driver-record field without dict-subclass forgery.

    Plain dicts and dict subclasses are read through the base class;
    real driver Record objects keep their own ``get`` (their values are
    still exact-type validated by the caller). A lying/raising ``get``
    is a malformed row, never a crash or a forged value.
    """
    # Classify by real type, not isinstance: a hostile __class__
    # property leaked KeyboardInterrupt/SystemExit/custom BaseException
    # with its secret verbatim, and a __class__=dict spoof crashed
    # dict.get with a raw TypeError (probe 2026-12-17, HOLES=25/29).
    # Honest dict subclasses still read through the base class.
    if issubclass(type(record), dict):
        return dict.get(record, key)
    getter = getattr(record, "get", None)
    if not callable(getter):
        return None
    try:
        return getter(key)
    except Exception:
        return None


def _clean_label(value) -> str | None:
    # Real type, not isinstance: hostile __class__ leaked BaseException
    # + secret, __class__=str spoof crashed str.__len__ raw (2026-12-17).
    if not issubclass(type(value), str):
        return None
    # Rebuild through the base class: a str subclass with a lying
    # strip()/__len__ used to attest a label it does not contain.
    if str.__len__(value) > MAX_RAW_LABEL_CHARS:
        return None
    plain = str.__getitem__(value, slice(None))
    # Canonical form first: NFD/fullwidth twins must land on the same
    # breakdown key instead of minting a parallel node type, and NBSP
    # (folded to a plain space by NFKC) must not split one label in two.
    normalized = unicodedata.normalize("NFKC", plain)
    # Zl/Zp checked before split(): split would silently fold a line
    # separator into a plain space and hide the log-forging character.
    if any(unicodedata.category(ch) in ("Zl", "Zp") for ch in normalized):
        return None
    cleaned = " ".join(normalized.split())
    if not cleaned or len(cleaned) > MAX_LABEL_CHARS:
        return None
    if not _has_visible_base(cleaned):
        return None
    if any(
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch).startswith("C")
        or unicodedata.category(ch) in ("Zl", "Zp")
        or "\ufe00" <= ch <= "\ufe0f"  # variation selectors: invisible twins
        or "\U000e0100" <= ch <= "\U000e01ef"
        for ch in cleaned
    ):
        return None
    if any(ch in _SEPARATOR_TWINS for ch in cleaned):
        return None
    if has_identifier_dot_lookalike(cleaned):
        return None
    # A Cyrillic/Latin homoglyph mix (``Аdmin``) is a look-alike type,
    # not a second honest label; pure single-script labels stay valid.
    if is_mixed_script_identifier(cleaned):
        return None
    # "+" is the multi-label key separator and "Unknown" is the reserved
    # unlabeled key: a real label using either would silently merge with
    # a different population in the breakdown. Reserved check by
    # visual-twin identity key: exact casefold let "unkn0wn" attest as
    # a real type beside the reserved bucket (2026-12-16 probe).
    if "+" in cleaned or _identity_key(cleaned) == _UNKNOWN_KEY:
        return None
    return cleaned


def _clean_labels(value) -> str | None:
    """Validate the whole label list, return the breakdown key.

    A list subclass forged labels[0]; a dirty second label was silently
    ignored beside a clean-looking first one.
    """
    if type(value) not in (list, tuple) or len(value) > MAX_LABELS:
        return None
    if not value:
        return "Unknown"
    cleaned = [_clean_label(label) for label in value]
    if any(label is None for label in cleaned):
        return None
    # Canonical label-set key: driver label order (["A","B"] vs ["B","A"])
    # and duplicates must not split one population across breakdown keys,
    # and secondary labels must not vanish beside the first one.
    return "+".join(sorted(set(cleaned)))


_NODE_STATES = ("visible", "deleted", "quarantined", "tombstone")
_EDGE_STATES = ("visible", "deleted", "quarantined")


_ABSENT = object()


def _state_field(record):
    """(present, value) for the row's state, without subclass forgery.

    Absence must be proven, not assumed from a None value: an explicit
    state=None attested visible totals for a row whose classification
    the query never produced. Dicts are read through the base class,
    driver Records through keys(), other record objects through a
    sentinel-default get; unprovable presence fails closed (present).
    """
    # Real type, not isinstance (hostile __class__ / dict spoof, as in
    # _record_field above); honest dict subclasses read via base class.
    if issubclass(type(record), dict):
        return dict.__contains__(record, "state"), dict.get(record, "state")
    keys = getattr(record, "keys", None)
    if callable(keys):
        try:
            present = False
            for index, key in enumerate(keys()):
                if index >= 1024:
                    return True, None
                if key == "state":
                    present = True
                    break
        except Exception:
            return True, None
        return present, _record_field(record, "state") if present else None
    getter = getattr(record, "get", None)
    if not callable(getter):
        return True, None
    try:
        value = getter("state", _ABSENT)
    except Exception:
        return True, None
    if value is _ABSENT:
        return False, None
    return True, value


def _clean_state(record, allowed) -> str | None:
    """Row state from the query; absent means visible (legacy rows).

    A present-but-unknown state (explicit None included) is malformed,
    never silently visible: soft-deleted/quarantined/tombstone rows
    must not be counted as live in the totals.
    """
    present, state = _state_field(record)
    if not present:
        return "visible"
    if type(state) is str and state in allowed:
        return state
    return None


def summarize_graph_quality(node_records, edge_records) -> dict:
    """Aggregate quality counts without inventing them.

    Malformed rows (labels as a bare string used to key the breakdown by its
    first character, cnt as str/bool/NaN/negative crashed or poisoned totals)
    are skipped and counted in ``malformed_records`` instead of being
    silently coerced into a clean-looking report. ``total_nodes`` /
    ``total_edges`` count visible rows only; deleted, quarantined and
    tombstone populations are reported separately, never as live.
    """
    node_types = defaultdict(int)
    total_nodes = 0
    hidden_nodes = {"deleted": 0, "quarantined": 0, "tombstone": 0}
    node_rows, malformed = _record_list(node_records)
    for record in node_rows:
        cnt = _clean_count(_record_field(record, "cnt"))
        key = _clean_labels(_record_field(record, "labels"))
        state = _clean_state(record, _NODE_STATES)
        # A grouped count never yields 0: a zero row attesting a phantom
        # type with count 0 is malformed, not a real breakdown entry.
        if cnt is None or cnt == 0 or key is None or state is None:
            malformed += 1
            continue
        if state != "visible":
            if hidden_nodes[state] + cnt > MAX_COUNT:
                malformed += 1
                continue
            hidden_nodes[state] += cnt
            continue
        if key not in node_types and len(node_types) >= MAX_BREAKDOWN_TYPES:
            malformed += 1
            continue
        # Per-row caps alone let 100k rows sum past any honest total;
        # a row that would overflow the aggregate is malformed, not
        # silently added into an absurd clean-looking number.
        if total_nodes + cnt > MAX_COUNT or node_types[key] + cnt > MAX_COUNT:
            malformed += 1
            continue
        node_types[key] += cnt
        total_nodes += cnt

    total_edges = 0
    hidden_edges = {"deleted": 0, "quarantined": 0}
    edge_rows, edge_malformed = _record_list(edge_records)
    malformed += edge_malformed
    for record in edge_rows:
        # Every row counts: reading only row 0 silently undercounted a
        # grouped/multi-row result into a clean-looking smaller total.
        cleaned_edges = _clean_count(_record_field(record, "cnt"))
        state = _clean_state(record, _EDGE_STATES)
        # Same as nodes: a grouped count() never yields 0 (an empty
        # graph returns no grouped row at all), so a zero edge row is
        # malformed, not an honest empty-graph attestation.
        if cleaned_edges is None or cleaned_edges == 0 or state is None:
            malformed += 1
        elif state != "visible":
            if hidden_edges[state] + cleaned_edges > MAX_COUNT:
                malformed += 1
            else:
                hidden_edges[state] += cleaned_edges
        elif total_edges + cleaned_edges > MAX_COUNT:
            malformed += 1
        else:
            total_edges += cleaned_edges

    return {
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "deleted_nodes": hidden_nodes["deleted"],
        "quarantined_nodes": hidden_nodes["quarantined"],
        "tombstone_nodes": hidden_nodes["tombstone"],
        "deleted_edges": hidden_edges["deleted"],
        "quarantined_edges": hidden_edges["quarantined"],
        "node_breakdown": dict(sorted(node_types.items())),
        "malformed_records": malformed,
    }


async def check_graph_quality(return_data: bool = False):
    if type(return_data) is not bool:
        raise ValueError("return_data must be a bool")
    graphiti_client = get_graphiti_client()
    # A hung driver must fail closed with a timeout, never hang the
    # report path or let a partial result be attested as complete.
    # bounded_await, not wait_for (2026-12-16 probe): a driver swallowing
    # CancelledError attested forged counts after the budget, and a
    # driver-raised TimeoutError leaked its message as budget expiry.
    graphiti = await bounded_await(
        graphiti_client.ensure_ready(), QUERY_TIMEOUT_SECONDS)

    # State is classified in Cypher by the reader predicates
    # themselves, not a hand-copied subset: the subset counted
    # reader-blocked rows as live -- nodes held by a pending/
    # unsettled erasure or a recall-group hold, derived episodes
    # with unknown lineage while any tombstone exists, edges whose
    # own uuid or an endpoint uuid is a tombstone target, and edges
    # touching a tombstone node. Deleted/tombstone keep their own
    # buckets; every other blocked row is quarantined, never visible.
    res_nodes = await bounded_await(
        graphiti.driver.execute_query(
            """
            MATCH (n)
            RETURN labels(n) AS labels,
                   CASE
                     WHEN n:FractalErasure THEN 'tombstone'
                     WHEN coalesce(n.deleted, false) = true THEN 'deleted'
                     WHEN """ + blocked_node("n") + """
                     THEN 'quarantined'
                     ELSE 'visible'
                   END AS state,
                   count(n) AS cnt
            """),
        QUERY_TIMEOUT_SECONDS)
    res_edges = await bounded_await(
        graphiti.driver.execute_query(
            """
            MATCH (a)-[r]->(b)
            RETURN CASE
                     WHEN coalesce(r.deleted, false) = true
                       OR coalesce(a.deleted, false) = true
                       OR coalesce(b.deleted, false) = true THEN 'deleted'
                     WHEN a:FractalErasure OR b:FractalErasure
                       OR NOT (""" + visible_edge("r", "a", "b") + """)
                     THEN 'quarantined'
                     ELSE 'visible'
                   END AS state,
                   count(r) AS cnt
            """),
        QUERY_TIMEOUT_SECONDS)

    def _records(result):
        try:
            return getattr(result, "records", None)
        except Exception:
            return None

    summary = summarize_graph_quality(_records(res_nodes), _records(res_edges))

    if return_data:
        return summary

    print(
        "\n📊 GRAPH QUALITY REPORT\n"
        "═════════════════════════════════════\n"
        f"Total Nodes (visible): {summary['total_nodes']}\n"
        f"Deleted Nodes: {summary['deleted_nodes']}\n"
        f"Quarantined Nodes: {summary['quarantined_nodes']}\n"
        f"Tombstone Nodes: {summary['tombstone_nodes']}\n"
        f"Total Edges (visible): {summary['total_edges']}\n"
        f"Deleted Edges: {summary['deleted_edges']}\n"
        f"Quarantined Edges: {summary['quarantined_edges']}\n"
        f"Malformed Records: {summary['malformed_records']}\n\n"
        "Breakdown by Type:\n"
    )
    for node_type, count in summary["node_breakdown"].items():
        print(f"  - {node_type}: {count}")

    print("\nNext: search-demo / l1 / l2 / l3\n")


if __name__ == "__main__":
    try:
        asyncio.run(check_graph_quality())
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
