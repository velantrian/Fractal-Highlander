"""Invisible/blank twins in context_builder must not mint parallel
identities or phantom facts.

Braille blank / private-use / unassigned / filler glyphs render as
nothing yet survived _one_line and _clean_id: "u1\\u2800" was a second
node beside honest "u1", an invisible-only summary attested as a fact
line, and "unknown\\u2800" dodged the unknown-placeholder refusal.
"""
import pytest

from queries.context_builder import _clean_id, _one_line, build_agent_context

GLYPHS = [
    "\u2800",  # braille blank
    "\ue000",  # private use Co
    "\U000f0000",  # supplementary private use Co
    "\u0378",  # unassigned Cn
    "\ufffc",  # object replacement
    "\u3164",  # Hangul filler
    "\uffa0",  # halfwidth filler
    "\u115f",
    "\u1160",
    "\u034f",  # combining grapheme joiner
    "\u17b4",
    "\u17b5",
]


@pytest.mark.parametrize("glyph", GLYPHS)
def test_one_line_drops_invisible_suffix(glyph):
    assert _one_line("Ada" + glyph, 240) == "Ada"
    assert _one_line(glyph + "Ada", 240) == "Ada"


@pytest.mark.parametrize("glyph", GLYPHS)
def test_one_line_invisible_only_is_none(glyph):
    assert _one_line(glyph, 240) is None
    assert _one_line(glyph * 3, 240) is None


@pytest.mark.parametrize("glyph", GLYPHS)
def test_clean_id_refuses_invisible_twin(glyph):
    assert _clean_id("u1" + glyph) is None
    assert _clean_id(glyph) is None


def test_one_line_combining_and_selector_only_is_none():
    assert _one_line("\u0301", 240) is None
    assert _one_line("\ufe0f", 240) is None
    assert _one_line("\U000e0100", 240) is None


def test_clean_id_combining_and_selector_refused():
    assert _clean_id("\u0301") is None
    assert _clean_id("u1\ufe0f") is None
    assert _clean_id("u1\U000e0100") is None


def test_unknown_twin_still_unknown():
    assert _one_line("unknown\u2800", 240) is None
    assert _one_line("unknown\ue000", 240) is None


def test_one_line_nfc_folds_twin_spelling():
    assert _one_line("cafe\u0301", 240) == "caf\u00e9"
    assert _clean_id("cafe\u0301") is None  # NFD id is a twin, refused
    assert _clean_id("caf\u00e9") == "caf\u00e9"


def test_honest_text_kept():
    assert _one_line("Велан", 240) == "Велан"
    assert _one_line("love \u2764\ufe0f", 240) == "love \u2764\ufe0f"
    assert _one_line("...", 240) == "..."
    assert _clean_id("u-1_2") == "u-1_2"
    assert _clean_id("🧠-1") == "🧠-1"


class _Edge:
    def __init__(self, src, tgt):
        self.source_node_uuid = src
        self.target_node_uuid = tgt
        self.relationship_type = "RELATES_TO"
        self.group_id = "personal"
        self.deleted = False
        self.erasure_quarantined = False
        self.erasure_quarantine = None
        self.valid_at = None
        self.invalid_at = None
        self.expired_at = None


class _Result:
    def __init__(self, edges=None, records=None):
        self.edges = edges or []
        self.records = records or []


class _Driver:
    def __init__(self, rows):
        self.rows = rows

    async def execute_query(self, query, **kwargs):
        return _Result(records=[dict(r) for r in self.rows])


class _Graphiti:
    def __init__(self, edges, rows):
        self._edges = edges
        self.driver = _Driver(rows)
        self.query = None

    async def search_(self, query, config=None, search_filter=None, group_ids=None):
        self.query = query
        return _Result(edges=self._edges)


def _row(uuid, name, summary, labels=None):
    return {
        "uuid": uuid,
        "labels": labels if labels is not None else ["Entity"],
        "name": name,
        "summary": summary,
        "content": None,
        "episode_body": None,
        "deleted": False,
        "erasure_quarantined": False,
        "erasure_quarantine": None,
        "group_id": "personal",
    }


@pytest.mark.asyncio
async def test_invisible_uuid_twin_edge_dropped():
    g = _Graphiti(
        [_Edge("src\u2800", "tgt")],
        [_row("src\u2800", "Ada", "honest summary"), _row("tgt", "Bob", "bob summary")],
    )
    assert await build_agent_context(g, "Ada") is None


@pytest.mark.asyncio
async def test_invisible_only_summary_not_a_fact():
    g = _Graphiti(
        [_Edge("src", "tgt")],
        [_row("src", "\u2800", "\ue000"), _row("tgt", "Bob", "bob summary")],
    )
    out = await build_agent_context(g, "Ada")
    # src falls back to its uuid, never renders the invisible phantom.
    assert out is not None
    assert "\u2800" not in out and "\ue000" not in out
    assert "- src RELATES_TO bob summary" in out


@pytest.mark.asyncio
async def test_entity_query_twin_folds_to_honest():
    g = _Graphiti(
        [_Edge("src", "tgt")],
        [_row("src", "Ada", "ada summary"), _row("tgt", "Bob", "bob summary")],
    )
    out = await build_agent_context(g, "Ada\u2800\ue000")
    assert g.query == "Ada"
    assert out is not None and "'Ada'" in out


@pytest.mark.asyncio
async def test_invisible_only_entity_refused():
    g = _Graphiti([], [])
    assert await build_agent_context(g, "\u2800\ue000") is None
    assert g.query is None


@pytest.mark.asyncio
async def test_invisible_label_does_not_shadow_episodic():
    g = _Graphiti(
        [_Edge("src", "tgt")],
        [
            _row("src", "Ada", None, labels=["\u2800", "Episodic"]),
            _row("tgt", "Bob", "bob summary"),
        ],
    )
    # Episodic path reads content/episode_body (both None) then summary/
    # name; the invisible label must not be the attested type.
    g.driver.rows[0]["episode_body"] = "episode text"
    out = await build_agent_context(g, "Ada")
    assert out is not None and "episode text" in out
