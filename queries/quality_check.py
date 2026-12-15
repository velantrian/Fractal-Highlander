import asyncio
import unicodedata
from collections import defaultdict

from core import get_graphiti_client
from core.text_utils import is_mixed_script_identifier


MAX_COUNT = 10**15
MAX_RECORDS = 100_000
MAX_LABELS = 64
MAX_LABEL_CHARS = 200
# Raw cap before strip: a multi-megabyte padding shell around a short
# label is refused, not scanned; small honest padding still works.
MAX_RAW_LABEL_CHARS = 1024


def _clean_count(value) -> int | None:
    if type(value) is not int or value < 0 or value > MAX_COUNT:
        return None
    return value


def _record_list(value) -> tuple[list, int]:
    """Only a real record list is trusted: a bare string/dict/int/generator
    used to crash iteration or be walked character/key by character, and a
    list subclass with lying __len__/__getitem__ forged whole rows."""
    if value is None:
        return [], 0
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
    if isinstance(record, dict):
        return dict.get(record, key)
    getter = getattr(record, "get", None)
    if not callable(getter):
        return None
    try:
        return getter(key)
    except Exception:
        return None


def _clean_label(value) -> str | None:
    if not isinstance(value, str):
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
    if any(
        unicodedata.category(ch).startswith("C")
        or unicodedata.category(ch) in ("Zl", "Zp")
        or "\ufe00" <= ch <= "\ufe0f"  # variation selectors: invisible twins
        or "\U000e0100" <= ch <= "\U000e01ef"
        for ch in cleaned
    ):
        return None
    # A Cyrillic/Latin homoglyph mix (``Аdmin``) is a look-alike type,
    # not a second honest label; pure single-script labels stay valid.
    if is_mixed_script_identifier(cleaned):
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
    return cleaned[0]


def summarize_graph_quality(node_records, edge_records) -> dict:
    """Aggregate quality counts without inventing them.

    Malformed rows (labels as a bare string used to key the breakdown by its
    first character, cnt as str/bool/NaN/negative crashed or poisoned totals)
    are skipped and counted in ``malformed_records`` instead of being
    silently coerced into a clean-looking report.
    """
    node_types = defaultdict(int)
    total_nodes = 0
    node_rows, malformed = _record_list(node_records)
    for record in node_rows:
        cnt = _clean_count(_record_field(record, "cnt"))
        key = _clean_labels(_record_field(record, "labels"))
        if cnt is None or key is None:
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
    edge_rows, edge_malformed = _record_list(edge_records)
    malformed += edge_malformed
    for record in edge_rows:
        # Every row counts: reading only row 0 silently undercounted a
        # grouped/multi-row result into a clean-looking smaller total.
        cleaned_edges = _clean_count(_record_field(record, "cnt"))
        if cleaned_edges is None or total_edges + cleaned_edges > MAX_COUNT:
            malformed += 1
        else:
            total_edges += cleaned_edges

    return {
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "node_breakdown": dict(sorted(node_types.items())),
        "malformed_records": malformed,
    }


async def check_graph_quality(return_data: bool = False):
    if type(return_data) is not bool:
        raise ValueError("return_data must be a bool")
    graphiti_client = get_graphiti_client()
    graphiti = await graphiti_client.ensure_ready()

    res_nodes = await graphiti.driver.execute_query(
        "MATCH (n) RETURN labels(n) AS labels, count(n) AS cnt"
    )
    res_edges = await graphiti.driver.execute_query("MATCH ()-[r]->() RETURN count(r) AS cnt")
    summary = summarize_graph_quality(
        getattr(res_nodes, "records", None), getattr(res_edges, "records", None)
    )

    if return_data:
        return summary

    print(
        "\n📊 GRAPH QUALITY REPORT\n"
        "═════════════════════════════════════\n"
        f"Total Nodes: {summary['total_nodes']}\n"
        f"Total Edges: {summary['total_edges']}\n"
        f"Malformed Records: {summary['malformed_records']}\n\n"
        "Breakdown by Type:\n"
    )
    for node_type, count in summary["node_breakdown"].items():
        print(f"  - {node_type}: {count}")

    print("\nNext: search-demo / l1 / l2 / l3\n")


if __name__ == "__main__":
    asyncio.run(check_graph_quality())
