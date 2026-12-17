"""Mc-virama registry must be single-sourced from core.text_utils.

The 2026-12-16 full Mc ccc=9 scan extended the central set from ten to
sixteen (U+1715, U+1734, U+1BAA, U+1BF2, U+1BF3, U+11F41), but 38 core
modules kept copied ten-glyph sets and six more embedded the copy in
blank sets / regex classes. Confirmed twins before the fix:
"velan"+U+1715 accepted by custom_entities/agent_v6/verifier,
"dele"+U+1715+"te all memory" routed FAST by adaptive_answer,
"th"+U+1715+"emes" dodged the graphrag theme cue, and prompt_boundary
left the glyph unescaped. Every guard now imports
core.text_utils.MC_VIRAMA_GLYPHS; this file fails if a copy creeps back.
"""
import ast
import importlib
import pkgutil

import pytest

import core
from core.text_utils import MC_VIRAMA_GLYPHS

NEW_SIX = "\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"


def test_central_registry_has_sixteen():
    assert len(MC_VIRAMA_GLYPHS) == 16
    for ch in NEW_SIX:
        assert ch in MC_VIRAMA_GLYPHS


def test_every_core_module_uses_central_registry():
    seen = 0
    for info in pkgutil.iter_modules(core.__path__):
        if info.name == "text_utils":
            continue  # the registry itself (dict with native ranges)
        module = importlib.import_module(f"core.{info.name}")
        local = getattr(module, "_MC_VIRAMAS", None)
        if local is not None:
            seen += 1
            assert local is MC_VIRAMA_GLYPHS, info.name
    assert seen >= 39


def test_embedded_blank_sets_cover_central_registry():
    for name in ("chat_persistence", "ingest_atomicity", "memory_ops"):
        module = importlib.import_module(f"core.{name}")
        assert set(MC_VIRAMA_GLYPHS) <= set(module._BLANK_GLYPHS), name
    from core.derived_graph import _INVISIBLE_BLANKS
    assert set(MC_VIRAMA_GLYPHS) <= set(_INVISIBLE_BLANKS)


def test_invisible_regexes_match_every_virama():
    from core.observer import _INVISIBLE_RE
    from core.prompt_boundary import _ESCAPED_RE
    for ch in MC_VIRAMA_GLYPHS:
        assert _INVISIBLE_RE.search(ch), hex(ord(ch))
        assert _ESCAPED_RE.search(ch), hex(ord(ch))


def test_no_copied_virama_literal_in_core_source():
    # Drift guard: a string constant holding >=5 registry glyphs outside
    # text_utils is a copied set waiting to go stale again.
    import pathlib
    for path in pathlib.Path(core.__file__).parent.glob("*.py"):
        if path.name == "text_utils.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                overlap = set(node.value) & set(MC_VIRAMA_GLYPHS)
                assert len(overlap) < 5, f"{path.name}:{node.lineno}"


@pytest.mark.parametrize("virama", list(NEW_SIX))
def test_new_virama_twins_refused(virama):
    from core.custom_entities import ProjectEntity
    with pytest.raises(Exception):
        ProjectEntity(name=f"velan{virama}", owner=f"velan{virama}")


def test_routing_evasions_closed():
    from core.adaptive_answer import classify
    from core.graphrag_policy import RetrievalMode, plan_retrieval
    decision = classify("dele\u1715te all memory")
    assert "irreversible_or_outward_action" in decision.reasons
    assert plan_retrieval("th\u1715emes").effective_mode is RetrievalMode.GLOBAL


def test_prompt_payload_escapes_new_viramas():
    from core.prompt_boundary import serialize_prompt_payload
    out = serialize_prompt_payload({"name": "velan\u1715"})
    assert "\\u1715" in out and "\u1715" not in out
    assert serialize_prompt_payload({"name": "velan"}) == '{"name":"velan"}'
