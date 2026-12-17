"""Viz export invisible/blank twin hardening.

Found 2026-12-15: visualization_export predated the invisible wave.
Private-use (Co), noncharacter (Cn), braille-blank and
object-replacement suffixes passed _text_or and _clean_id, so
"Admin"+U+2800 minted a twin node label/group/edge and a twin id;
invisible-only and combining-only labels were attested instead of
the fallback; NBSP/ideographic-space and NFD spellings twinned the
plain label; tab/newline vanished and joined words; an export path
with invisible glyphs opened a second file rendering as the honest
one.
"""

from types import SimpleNamespace

import pytest

from visualization.visualization_export import (
    _clean_id,
    _text_or,
    export_graph_for_vis,
    validate_export_path,
)

INVISIBLE_SUFFIXES = [
    "\ue000",          # private use Co
    "\U000f0000",      # supplementary private use
    "\ufdd0",          # noncharacter Cn
    "\ufffe",          # noncharacter
    "\u2800",          # braille blank
    "\ufffc",          # object replacement
    "\u20dd",          # enclosing mark Me
    "\u034f",          # combining grapheme joiner
    "\u17b4",          # Khmer inherent
    "\u3164",          # Hangul filler
    "\ufe0f",          # variation selector
]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_text_suffix_twin_folds(suffix):
    assert _text_or("Admin" + suffix, "FB") == "Admin"


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_id_suffix_twin_refused(suffix):
    assert _clean_id("node-1" + suffix) is None


@pytest.mark.parametrize("text", ["\ue000", "\u2800", "\u0301",
                                  "\u20dd", "\u00a0", "\u3000"])
def test_invisible_only_text_is_fallback(text):
    assert _text_or(text, "FB") == "FB"


def test_whitespace_and_nfd_twins_fold():
    assert _text_or("a\u00a0b", "FB") == "a b"
    assert _text_or("a\u3000b", "FB") == "a b"
    assert _text_or("a  b", "FB") == "a b"
    assert _text_or("a\tb\nc", "FB") == "a b c"
    assert _text_or("Cafe\u0301", "FB") == "Café"


def test_honest_text_kept():
    assert _text_or("Велан", "FB") == "Велан"
    assert _text_or("हिन्दी", "FB") == "हिन्दी"
    assert _text_or("—", "FB") == "—"
    assert _clean_id("node-1") == "node-1"


@pytest.mark.parametrize("path", [
    "/tmp/\ue000graph.json",
    "/tmp/graph\u2800.json",
    "/tmp/graph\u00a0.json",
    "/tmp/graph\ufffc.json",
    "/tmp/\u0301.json",
    "\u2800",
])
def test_invisible_export_path_refused(path):
    with pytest.raises(ValueError):
        validate_export_path(path)


def test_honest_export_path_kept(tmp_path):
    target = tmp_path / "my graph.json"
    assert validate_export_path(str(target)) == target.resolve()


@pytest.mark.asyncio
async def test_export_folds_twin_group_and_label():
    nodes = [
        {"uuid": "n1", "name": "Admin\u2800", "labels": ["Entity"],
         "group_id": "personal\ue000", "summary": "s"},
        {"uuid": "n2", "name": "\ue000", "labels": ["Entity"],
         "group_id": "personal", "summary": "\u0301"},
    ]
    edges = [{"source": "n1", "target": "n2",
              "type": "KNOWS\u2800", "fact": "f\u00a0g"}]
    calls = {"n": 0}

    class Driver:
        async def execute_query(self, query, **kwargs):
            calls["n"] += 1
            return SimpleNamespace(
                records=nodes if calls["n"] == 1 else edges)

    data = await export_graph_for_vis(SimpleNamespace(driver=Driver()))
    by_id = {n["id"]: n for n in data["nodes"]}
    assert by_id["n1"]["label"] == "Admin"
    assert by_id["n1"]["group"] == "personal"
    assert by_id["n2"]["label"] == "Entity:n2"
    assert by_id["n2"]["title"] == ""
    assert data["edges"][0]["label"] == "KNOWS"
    assert data["edges"][0]["title"] == "f g"
