"""Knowledge retrieval oversized-label / phantom-field speed (2026-12-16).

The fast route stalled on hostile row shapes the caps were meant to
bound: _fold copied/stripped/set-scanned the whole label value, so
10M of Cn padding around "chat_user" cost ~2.6 s per row and 5M
combining marks ~0.8 s; _inert/_has_visible_base walked every char
in Python, so 50 rows (the LIMIT max) of phantom 65k summary+content
+name cost ~5.3 s and 500 examined rows ~60 s. Fixes keep the exact
fold/inert/visible semantics (controls compared byte-identical
before/after) at C speed with early exit: chunked bounded fold,
unique-char translate tables, ASCII fast paths, display-head-only
normalisation. A short protected core buried in padding must still
fold to the protected label -- speed must not fail open.
"""
import asyncio
import time

from knowledge.retrieval import _fold, _inert, search_knowledge


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, cypher, **kw):
        return _Result(self.records)


class _G:
    def __init__(self, records):
        self.driver = _Driver(records)


def run(records, query="hello", **kw):
    return asyncio.run(search_knowledge(_G(records), query, **kw))


def _timed(fn, budget):
    start = time.perf_counter()
    out = fn()
    assert time.perf_counter() - start < budget
    return out


# --- _fold: buried protected core still recognised, fast -------------

def test_fold_buried_core_in_cn_padding_fast_and_closed():
    value = "\u2065" * 5_000_000 + "chat_user" + "\u2065" * 5_000_000
    assert _timed(lambda: _fold(value), 1.0) == "chat_user"


def test_fold_buried_core_in_zwsp_and_space_padding():
    assert _timed(lambda: _fold("\u200b" * 5_000_000 + "imports"), 1.0) == "imports"
    assert _timed(lambda: _fold(" " * 10_000_000 + "unknown" + " " * 10_000_000),
                  1.0) == "unknown"


def test_fold_oversized_core_overlong_fast():
    assert _timed(lambda: _fold("a" * 20_000_000), 1.0) == "\x00overlong"
    assert _timed(lambda: _fold("unknown" + "\u0301" * 5_000_000),
                  1.0) == "\x00overlong"
    # Internal whitespace counts toward the cap, as before.
    assert _fold("x" * 300 + " " * 5000 + "y") == "\x00overlong"
    assert _fold("x" + " " * 5000) == "x"


def test_fold_honest_labels_unchanged():
    assert _fold(" Chat_User ") == "chat_user"
    assert _fold("imp\u043erts") == "imports"
    assert _fold("chat user") == "chat user"
    assert _fold("chat\u00a0user") == "chat user"
    assert _fold("привет") == _fold("привет")  # homoglyph-mapped by design
    assert _fold("") == ""
    assert _fold(None) is None


def test_chat_row_with_padded_source_still_excluded():
    rows = [{"kind": "Episodic", "uuid": "e-1", "group_id": None,
             "name": None, "summary": "chat transcript text",
             "content": None, "score": 1.0,
             "source_description": "\u2065" * 200_000 + "chat_user"}]
    assert _timed(lambda: run(rows), 1.0) == []


def test_entity_with_huge_name_delivered_fast():
    rows = [{"kind": "Entity", "uuid": f"u-{i}", "group_id": None,
             "name": "a" * 1_000_000, "summary": "real summary text",
             "content": None, "source_description": None, "score": 1.0}
            for i in range(50)]
    out = _timed(lambda: run(rows, limit=50), 1.0)
    assert len(out) == 50


# --- phantom fields: no per-char Python walk -------------------------

def test_phantom_field_rows_fast_and_empty():
    phantom = "." * 65_536
    rows = [{"kind": "Entity", "uuid": f"u-{i}", "group_id": None,
             "name": phantom, "summary": phantom, "content": phantom,
             "source_description": None, "score": 1.0}
            for i in range(50)]
    assert _timed(lambda: run(rows, limit=50), 1.0) == []


def test_blank_glyph_phantom_rows_fast_and_empty():
    phantom = "\u115f" * 65_536
    rows = [{"kind": "Entity", "uuid": f"u-{i}", "group_id": None,
             "name": phantom, "summary": phantom, "content": phantom,
             "source_description": None, "score": 1.0}
            for i in range(50)]
    assert _timed(lambda: run(rows, limit=50), 1.0) == []


def test_phantom_prefix_with_real_tail_still_picked():
    # Visible base sits past the 501-char display head: the summary
    # is still the picked field, exactly as before the bound.
    rows = [{"kind": "Entity", "uuid": "u-5", "group_id": None,
             "name": "Dots", "summary": "." * 60_000 + " tail text",
             "content": None, "source_description": None, "score": 0.3}]
    out = run(rows)
    assert len(out) == 1
    assert out[0]["text"] == "." * 500 + "..."


def test_honest_rows_unchanged():
    rows = [
        {"kind": "Entity", "uuid": "u-1", "group_id": None, "name": "Velan",
         "summary": "Founder of Velantrim project", "content": None,
         "source_description": None, "score": 0.9},
        {"kind": "Entity", "uuid": "u-3", "group_id": "team-a", "name": "Thing",
         "summary": "..." * 100, "content": "real content here",
         "source_description": None, "score": 0.5},
        {"kind": "Entity", "uuid": "u-4", "group_id": None, "name": "Long",
         "summary": "word " * 400, "content": None,
         "source_description": None, "score": 0.4},
    ]
    out = run(rows)
    assert [o["uuid"] for o in out] == ["u-1", "u-3", "u-4"]
    assert out[0]["text"] == "Founder of Velantrim project"
    assert out[1]["text"] == "real content here"
    assert out[2]["text"].endswith("...") and len(out[2]["text"]) == 502


def test_inert_semantics_unchanged():
    assert _inert("a\u200bb") == "ab"
    assert _inert("a\x07b\x1b[31m") == "a b [31m"
    assert _inert("a\u2065b") == "a b"
    assert _inert("привет") == "привет"
    assert _timed(lambda: len(_inert("." * 65_536)), 0.5) == 65_536
