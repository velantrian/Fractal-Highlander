import asyncio
import itertools
import json
import logging
import os
import tempfile
import unicodedata
from pathlib import Path

from core import get_graphiti_client
from core.erasure_guard import visible_edge, visible_node
from core.text_utils import is_mixed_script_identifier

logger = logging.getLogger(__name__)

PUBLIC_STATIC_DIR = (Path(__file__).resolve().parent.parent / "static").resolve()
CANONICAL_PUBLIC_GRAPH_DATA = (PUBLIC_STATIC_DIR / "graph_data.json").resolve()

MAX_EXPORT_LIMIT = 5000
# A hung driver must not hang the export forever: the sync record scan is
# bounded, but the await itself was not (2026-12-15).
DRIVER_QUERY_TIMEOUT_SECONDS = 30.0


def _validate_limit(limit) -> int:
    # nan/bool/str/huge limits must never reach Cypher as $limit
    # (DB, 2026-12-15). Exact int only: an int subclass with lying
    # comparisons passed 10**9 through, and its __mul__ forged the
    # record-scan cap into an endless scan (2026-12-15).
    if type(limit) is not int:
        raise ValueError("limit must be an integer")
    if not 1 <= limit <= MAX_EXPORT_LIMIT:
        raise ValueError(f"limit must be within [1, {MAX_EXPORT_LIMIT}]")
    return limit


def validate_export_path(filename: str) -> Path:
    """Reject alternate graph-data filenames inside the public static tree.

    The canonical ``static/graph_data.json`` path is safe because the application
    explicitly blocks it on the public static mount and serves it only through
    the authenticated visualization route. Exports outside ``static`` remain
    available for operator tooling and are not exposed by the web application.
    """
    if isinstance(filename, str):
        filename = _exact_str(filename)
        if filename is None:
            raise ValueError("filename must be a string path")
    elif isinstance(filename, os.PathLike):
        try:
            filename = os.fspath(filename)
        except Exception:  # noqa: BLE001 - hostile __fspath__
            raise ValueError("filename must be a string path") from None
        filename = _exact_str(filename)
        if filename is None:
            raise ValueError("filename must be a string path")
    else:
        raise ValueError("filename must be a string path")
    if not filename.strip():
        raise ValueError("filename must not be empty")
    if any(
        unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        for c in filename
    ):
        # Newline/bidi in the path forges console/log lines when the
        # export prints where it wrote (2026-12-15).
        raise ValueError("filename must not contain control characters")
    if len(filename) > 4096:
        raise ValueError("filename is too long")
    path = Path(filename).expanduser().resolve()
    try:
        path.relative_to(PUBLIC_STATIC_DIR)
    except ValueError:
        return path

    if path != CANONICAL_PUBLIC_GRAPH_DATA:
        raise ValueError(
            "visualization export inside public static is restricted to "
            "static/graph_data.json"
        )
    return path


_TEXT_SCAN_CAP = 65_536


def _exact_str(value) -> str | None:
    """Exact str copy of a str (subclass methods are never invoked)."""
    if type(value) is str:
        return value
    if isinstance(value, str):
        try:
            return str.__str__(value)
        except Exception:  # noqa: BLE001 - hostile subclass
            return None
    return None


# Cc/Cf/Cs/Zl/Zp ranges (unicodedata, Unicode 15) plus invisible
# joiner/filler marks that render as nothing in a label (variation
# selectors, Hangul fillers, CGJ, Khmer inherent, Mongolian FVS).
_INVISIBLE_RANGES = (
    (0x0000, 0x001F), (0x007F, 0x009F), (0x00AD, 0x00AD),
    (0x034F, 0x034F), (0x0600, 0x0605), (0x061C, 0x061C),
    (0x06DD, 0x06DD), (0x070F, 0x070F), (0x0890, 0x0891),
    (0x08E2, 0x08E2), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x2028, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xD800, 0xDFFF),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFFB), (0x110BD, 0x110BD), (0x110CD, 0x110CD),
    (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0001, 0xE0001), (0xE0020, 0xE007F), (0xE0100, 0xE01EF),
)
_INVISIBLE_TABLE = {
    o: None for lo, hi in _INVISIBLE_RANGES for o in range(lo, hi + 1)
}


def _text_or(value, fallback: str, cap: int = 200) -> str:
    # Exported labels/titles are rendered in the browser: bound them and
    # strip format/control/invisible chars so one row cannot bloat or
    # spoof the view. Head-bounded C-speed translate+strip: the old
    # per-char Python loop cost ~16ms on a 65k-space field, i.e. minutes
    # across a 5000-node export (2026-12-15). Result is identical: the
    # old loop's early stop was always dominated by the final [:cap].
    text = _exact_str(value)
    if text is None:
        return fallback
    cleaned = text[:_TEXT_SCAN_CAP].translate(_INVISIBLE_TABLE).strip()
    return cleaned[:cap] if cleaned else fallback


def _clean_id(value) -> str | None:
    """Bounded inert id text, or None; huge ints never reach str().

    Exact int only: an int subclass forged "victim-uuid" via __str__
    and smuggled a 401-char id past the cap via a lying __abs__
    (2026-12-15).
    """
    if type(value) is int:
        if abs(value) >= 10**257:
            return None
        return str(value)
    text = _exact_str(value)
    if text is None or not text or len(text) > 256:
        return None
    if any(
        unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} or c.isspace()
        for c in text
    ):
        # Padded/whitespace uuid is a look-alike of the clean id, not the
        # same node (identity policy, 2026-12-15).
        return None
    if unicodedata.normalize("NFKC", text) != text:
        # NFD/fullwidth twin of a clean id must not mint a second node
        # that renders as the first (2026-12-15).
        return None
    if is_mixed_script_identifier(text):
        # Mixed-script homoglyph / variation-selector / enclosing-mark
        # twin, same policy as identity/erasure (2026-12-15).
        return None
    return text


def _record_get(rec, key):
    """Stored value for key, or None; subclass get/__getitem__ never run.

    Dict records are read through the base class (a dict subclass forged
    a victim uuid and a fake name, 2026-12-15); a real driver Record
    keeps its get(), and every value is exact-validated downstream.
    """
    if isinstance(rec, dict):
        return dict.get(rec, key)
    get = getattr(rec, "get", None)
    if get is None:
        return None
    return get(key)


def _node_from_record(rec) -> tuple[str, dict] | None:
    """One malformed record is skipped, never truncates the whole export.

    The whole parse is isolated: hostile labels containers, rec.get, or
    str subclasses used to raise past the old narrow try and lose every
    good node while skipped_records stayed 0 (2026-12-15).
    """
    try:
        uuid_text = _clean_id(_record_get(rec, "uuid"))
        labels = _record_get(rec, "labels")
        if uuid_text is None:
            return None
        # Exact container + plain-str elements only: a list subclass
        # __contains__ and an EqStr element both forged type Community
        # for an Entity row (2026-12-15).
        if type(labels) not in (list, tuple, set) or len(labels) > 64:
            return None
        plain_labels = {_exact_str(label) for label in labels}
        node_type = "Community" if "Community" in plain_labels else "Entity"
        return uuid_text, {
            "id": uuid_text,
            "label": _text_or(_record_get(rec, "name"),
                               f"{node_type}:{uuid_text[:4]}"),
            "title": _text_or(_record_get(rec, "summary"), "", cap=500),
            "type": node_type,
            "group": _text_or(_record_get(rec, "group_id"), "default"),
            "size": 30 if node_type == "Community" else 20,
        }
    except Exception:  # noqa: BLE001 - malformed/hostile driver record
        return None


def _bounded_records(records, scan_cap: int):
    """(records_to_scan, malformed_container) with a hard scan bound.

    The Cypher LIMIT already bounds a healthy driver; a driver returning
    an unbounded iterable (or a string/dict) must not hang the export —
    the sync scan blocks the event loop, so no outer timeout can fire
    (2026-12-15). Overflow past the cap is counted by the caller as
    skipped via the truncated flag on the returned list length.
    """
    if records is None:
        return [], False
    if isinstance(records, (str, bytes, dict)):
        return [], True
    # A container/iterator raising mid-stream keeps the records already
    # read and reports malformed; it must not lose the whole export.
    scanned = []
    try:
        for rec in itertools.islice(iter(records), scan_cap):
            scanned.append(rec)
    except Exception:  # noqa: BLE001 - hostile/broken driver iterable
        return scanned, True
    return scanned, False


async def _run_query(driver, query, **params):
    """One bounded driver query; a hung driver fails the export honestly
    instead of hanging it forever (2026-12-15)."""
    async def _call():
        if hasattr(driver, "execute_query"):
            res = await driver.execute_query(query, **params)
            return res.records
        async with driver.session() as session:
            res = await session.run(query, **params)
            return await res.list()

    return await asyncio.wait_for(
        _call(), timeout=DRIVER_QUERY_TIMEOUT_SECONDS
    )


async def export_graph_for_vis(graphiti, limit: int = 500):
    """Export the bounded active Entity/Community graph for the authenticated D3 view."""
    limit = _validate_limit(limit)
    try:
        driver = getattr(graphiti, "driver", None)
        if driver is None:
            driver = getattr(graphiti, "_driver", None)
    except Exception:  # noqa: BLE001 - hostile driver property
        driver = None
    # Identity, not truthiness: a driver __bool__ must not crash export.
    if driver is None or driver is False:
        logger.error("Graphiti driver not found for export")
        return {
            "nodes": [],
            "edges": [],
            "error": "No driver",
            "statistics": {"total_nodes": 0, "total_edges": 0, "node_types": []},
            "skipped_records": 0,
        }

    nodes_map = {}
    edges_list = []
    skipped = 0
    error = None

    query_nodes = """
    MATCH (n)
    WHERE (n:Entity OR n:Community)
      AND n.uuid IS NOT NULL
      AND """ + visible_node("n") + """
    RETURN n.uuid as uuid, n.name as name, labels(n) as labels, n.group_id as group_id, n.summary as summary
    LIMIT $limit
    """

    try:
        records_nodes = await _run_query(driver, query_nodes, limit=limit)

        scanned_nodes, malformed = _bounded_records(records_nodes, limit * 2)
        if malformed:
            skipped += 1
        for rec in scanned_nodes:
            if len(nodes_map) >= limit:
                skipped += 1  # driver returned more than asked: cap holds
                continue
            parsed = _node_from_record(rec)
            if parsed is None:
                skipped += 1
                continue
            uuid_text, node = parsed
            if uuid_text in nodes_map:
                # Duplicate uuid must not silently overwrite the first
                # node (int 1 vs "1" collide after str()).
                skipped += 1
                continue
            nodes_map[uuid_text] = node

    except Exception as e:  # noqa: BLE001
        logger.error("Error exporting nodes: %s", type(e).__name__)
        error = "node export failed"

    selected_node_uuids = list(nodes_map)
    if not selected_node_uuids:
        result = {
            "nodes": [],
            "edges": edges_list,
            "statistics": {
                "total_nodes": 0,
                "total_edges": 0,
                "node_types": [],
            },
            "skipped_records": skipped,
        }
        if error:
            result["error"] = error
        return result

    query_edges = """
    MATCH (n)-[r]->(m)
    WHERE (n:Entity OR n:Community)
      AND (m:Entity OR m:Community)
      AND n.uuid IS NOT NULL
      AND m.uuid IS NOT NULL
      AND n.uuid IN $node_uuids
      AND m.uuid IN $node_uuids
      AND """ + visible_edge("r", "n", "m") + """
    RETURN n.uuid as source, m.uuid as target, type(r) as type, r.fact as fact
    LIMIT $edge_limit
    """

    try:
        records_edges = await _run_query(
            driver,
            query_edges,
            node_uuids=selected_node_uuids,
            edge_limit=limit * 2,
        )

        scanned_edges, malformed = _bounded_records(records_edges, limit * 4)
        if malformed:
            skipped += 1
        seen_edges = set()
        for rec in scanned_edges:
            try:
                src = _record_get(rec, "source")
                tgt = _record_get(rec, "target")
                rel_type = _record_get(rec, "type")
                fact = _record_get(rec, "fact")
            except Exception:  # noqa: BLE001 - malformed driver record
                skipped += 1
                continue
            # The Cypher query already restricts both endpoints to the exported
            # node UUID set before LIMIT. Keep this defensive check so malformed
            # driver results still cannot create dangling D3 links.
            if len(edges_list) >= limit * 2:
                skipped += 1
                continue
            # bool True must not match node "True" via str() coercion;
            # huge ints / hostile str subclasses are one skipped edge,
            # never a lost edge export (2026-12-15).
            src_text = _clean_id(src)
            tgt_text = _clean_id(tgt)
            if (
                src_text is not None and tgt_text is not None
                and src_text in nodes_map and tgt_text in nodes_map
            ):
                edge = {
                    "source": src_text,
                    "target": tgt_text,
                    "label": _text_or(rel_type, "RELATES_TO"),
                    "title": _text_or(fact, "", cap=500),
                    "arrows": "to",
                }
                # Exact duplicate rows are one edge, not five: repeats
                # inflated total_edges and stacked identical D3 links
                # (2026-12-15). Parallel edges with a different fact
                # stay distinct.
                edge_key = (edge["source"], edge["target"],
                            edge["label"], edge["title"])
                if edge_key in seen_edges:
                    skipped += 1
                    continue
                seen_edges.add(edge_key)
                edges_list.append(edge)
            else:
                skipped += 1

    except Exception as e:  # noqa: BLE001
        logger.error("Error exporting edges: %s", type(e).__name__)
        error = "edge export failed"

    nodes_data = list(nodes_map.values())

    result = {
        "nodes": nodes_data,
        "edges": edges_list,
        "statistics": {
            "total_nodes": len(nodes_data),
            "total_edges": len(edges_list),
            "node_types": sorted({n["type"] for n in nodes_data}),
        },
        "skipped_records": skipped,
    }
    if error:
        result["error"] = error
    return result


async def export_to_file(graphiti, filename: str = "visualization/graph_data.json"):
    output_path = validate_export_path(filename)
    data = await export_graph_for_vis(graphiti)
    if data.get("error") and output_path.is_file():
        # A failed export must not overwrite the last good graph with an
        # empty error payload (2026-12-15). A fresh path still receives
        # the error payload so the failure stays visible.
        print(f"⚠️ Export incomplete: {data['error']}; kept previous {output_path}")
        return data
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replace via a unique private temp file: a crash mid-write
    # must not leave a torn graph_data.json for the authenticated route,
    # a predictable .tmp could be pre-planted as a hardlink and truncated
    # through, and graph summaries/facts are private (mkstemp = 0600).
    # The temp file never lives inside the public static tree: the
    # static mount blocks only the exact graph_data.json name, so a
    # leftover .graph_data.*.tmp there would be publicly servable
    # private graph data (2026-12-15). Sibling dir keeps the replace
    # on the same filesystem in the normal layout.
    try:
        output_path.relative_to(PUBLIC_STATIC_DIR)
        tmp_dir = PUBLIC_STATIC_DIR.parent
    except ValueError:
        tmp_dir = output_path.parent
    fd, tmp_name = tempfile.mkstemp(
        dir=tmp_dir, prefix=".graph_data.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        # Directory-swap guard: if a path component was swapped for a
        # symlink after validation, the resolved parent no longer
        # matches and the private graph must not land in the new tree.
        if output_path.parent.resolve() != output_path.parent:
            raise ValueError("export directory changed during write")
        tmp_path.replace(output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    statistics = data.get("statistics") or {}
    print(f"✅ Exported to {output_path}")
    print(f"   Nodes: {statistics.get('total_nodes', 0)}")
    print(f"   Edges: {statistics.get('total_edges', 0)}")
    if data.get("error"):
        print(f"   ⚠️ Export incomplete: {data['error']}")
    return data


async def test_export():
    graphiti_client = get_graphiti_client()
    graphiti = await graphiti_client.ensure_ready()
    await export_to_file(graphiti)


if __name__ == "__main__":
    asyncio.run(test_export())
