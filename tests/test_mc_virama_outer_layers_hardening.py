"""Outer layers must use the central Mc-virama registry (16 glyphs).

The 2026-12-16 full Mc ccc=9 scan extended core.text_utils from ten to
sixteen (U+1715, U+1734, U+1BAA, U+1BF2, U+1BF3, U+11F41; U+1B44 was
also absent from the 9-glyph copies), and the core modules were moved
to MC_VIRAMA_GLYPHS, but 34 outer files (layers/knowledge/queries/
experience/api/visualization/eval/scripts/app.py/main.py/
simple_chat_agent.py/mcp_server/benchmarks/src/fractal_lab) kept
copied 9-10 glyph sets. Confirmed before the fix: "velan"+U+1715 was
kept as an invisible twin by knowledge.retrieval's strip table and
eval.retrieval_eval._has_bad_chars returned False for it (True for the
old U+A953). Every outer guard that already imports core now imports
the central set; standalone modules with no core import (fractal_lab
backends, benchmarks, three scripts) carry a full 16-glyph mirror
pinned here, so a future registry extension fails this file instead
of silently going stale.
"""
import ast
import importlib
import importlib.util
import pathlib
import sys

import pytest

from core.text_utils import MC_VIRAMA_GLYPHS

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

NEW = "\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41\u1b44"

CENTRAL_MODULES = [
    "layers.l1_consolidation", "layers.l2_semantic", "layers.l3_fractal",
    "knowledge.ingest", "knowledge.retrieval",
    "queries.context_builder", "queries.dedupe", "queries.dedupe_entities",
    "queries.quality_check", "queries.search_strategies",
    "experience.models", "experience.retrieval", "experience.writer",
    "api.jobs", "visualization.visualization_export",
    "eval.agent_memory_adversarial",
    "app", "main", "simple_chat_agent", "mcp_server.server",
]
CENTRAL_SCRIPTS = [
    "scripts/_diagnostics.py", "scripts/audit_group_ids.py",
    "scripts/backfill_episode_embeddings.py", "scripts/backup_manifest.py",
    "scripts/diagnose.py", "scripts/erasure_dry_run.py",
]
MIRROR_MODULES = [
    "fractal_lab.backends.base", "fractal_lab.backends.ladybug_adapter",
    "fractal_lab.backends.sqlite_meta",
]
MIRROR_FILES = [
    "benchmarks/benchmark.py", "scripts/generate_project_map.py",
    "scripts/json_to_markdown_manifest.py", "scripts/_api_client.py",
]


def _load(rel):
    name = "outer_virama_" + rel.replace("/", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", CENTRAL_MODULES)
def test_outer_module_uses_central_registry(name):
    module = importlib.import_module(name)
    assert module._MC_VIRAMAS is MC_VIRAMA_GLYPHS, name


@pytest.mark.parametrize("rel", CENTRAL_SCRIPTS)
def test_outer_script_uses_central_registry(rel):
    assert _load(rel)._MC_VIRAMAS is MC_VIRAMA_GLYPHS, rel


@pytest.mark.parametrize("name", MIRROR_MODULES)
def test_standalone_lab_mirror_matches_central(name):
    module = importlib.import_module(name)
    assert set(module._MC_VIRAMAS) == set(MC_VIRAMA_GLYPHS), name


@pytest.mark.parametrize("rel", MIRROR_FILES)
def test_standalone_file_mirror_matches_central(rel):
    assert set(_load(rel)._MC_VIRAMAS) == set(MC_VIRAMA_GLYPHS), rel


def test_no_copied_virama_literal_outside_mirrors():
    # Drift guard: a string constant holding >=5 registry glyphs in an
    # outer (non-core, non-test) file is a copied set, unless it is one
    # of the pinned standalone mirrors above.
    mirrors = {ROOT / rel for rel in MIRROR_FILES} | {
        ROOT / "src/fractal_lab/backends" / f"{n}.py"
        for n in ("base", "ladybug_adapter", "sqlite_meta")}
    skip_dirs = {".venv", "core", "tests", "experiments", "__pycache__"}
    for path in ROOT.rglob("*.py"):
        if skip_dirs & set(path.relative_to(ROOT).parts) or path in mirrors:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                overlap = set(node.value) & set(MC_VIRAMA_GLYPHS)
                assert len(overlap) < 5, f"{path.relative_to(ROOT)}:{node.lineno}"


@pytest.mark.parametrize("virama", list(NEW))
def test_new_virama_twin_closed_in_outer_guards(virama):
    import app as app_module
    import knowledge.retrieval as knowledge_retrieval
    from eval.retrieval_eval import _has_bad_chars
    from experience.retrieval import _clean_tool_name
    from knowledge.ingest import _clean_label
    from layers.l2_semantic import _clean_id as l2_id
    from queries.search_strategies import _clean_group_id
    from visualization.visualization_export import _clean_id as viz_id

    assert app_module._clean_identifier("velan" + virama) is None
    assert "velan" + virama != "velan"
    assert ("velan" + virama).translate(
        knowledge_retrieval._INVISIBLE_TABLE) == "velan"
    assert _has_bad_chars("velan" + virama)
    assert _clean_tool_name("shell" + virama) is None
    with pytest.raises(ValueError):
        _clean_label("velan" + virama, "source_description")
    assert l2_id("velan" + virama) in (None, "")  # refused, never "velan"
    assert _clean_group_id("velan" + virama) in (None, "")
    assert viz_id("velan" + virama) in (None, "")


def test_honest_names_still_pass_outer_guards():
    import app as app_module
    from eval.retrieval_eval import _has_bad_chars
    from experience.retrieval import _clean_tool_name

    assert app_module._clean_identifier("velan") == "velan"
    assert not _has_bad_chars("velan")
    assert _clean_tool_name("shell") == "shell"
