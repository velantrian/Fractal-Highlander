"""Egyptian blank / format-Mn twins in operator scripts.

Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
notehead (U+1D159, So) render as nothing yet carry visible
categories; format-Mn (Mongolian FVS, Egyptian mirror/damaged
U+13440/U+13447-U+13455, Khitan filler U+16FE4) likewise. Before
the fix they minted twin report lines, twin credentials, twin
module paths and a twin API host beside the honest spelling.
Lost sign U+13443 / real notehead U+1D158 stay legal.
"""
import importlib.util
import sys
from pathlib import Path

import pytest
from tests.support.egyptian import LOST_SIGN

ROOT = Path(__file__).resolve().parents[1]
BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = ["\u180f", "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]
ALL = BLANKS + FORMAT_MN
LOST = LOST_SIGN
NOTEHEAD = "\U0001d158"


def load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mods():
    return {
        "diag": load("_diagnostics", "scripts/_diagnostics.py"),
        "diagnose": load("diagnose", "scripts/diagnose.py"),
        "backup": load("scripts_backup_manifest", "scripts/backup_manifest.py"),
        "erasure": load("scripts_erasure_dry_run", "scripts/erasure_dry_run.py"),
        "projmap": load("generate_project_map", "scripts/generate_project_map.py"),
        "jsonmd": load("json_to_markdown_manifest",
                       "scripts/json_to_markdown_manifest.py"),
        "api": load("_api_client", "scripts/_api_client.py"),
        "backfill": load("backfill_episode_embeddings",
                         "scripts/backfill_episode_embeddings.py"),
        "audit": load("audit_group_ids", "scripts/audit_group_ids.py"),
    }


@pytest.mark.parametrize("glyph", ALL)
def test_diagnostics_inert_and_env(mods, glyph):
    diag = mods["diag"]
    assert diag.inert("personal" + glyph) == "personal"
    assert diag.inert(glyph) == "?"
    assert diag.clean_env_value("sk-abc" + glyph) is None
    assert diag.clean_env_value(glyph) is None


@pytest.mark.parametrize("glyph", ALL)
def test_diagnose_clean_env(mods, glyph):
    assert mods["diagnose"]._clean_env("sk-abc" + glyph) is None
    assert mods["diagnose"]._clean_env(glyph) is None


@pytest.mark.parametrize("glyph", ALL)
def test_backup_and_erasure_inert(mods, glyph):
    assert glyph not in mods["backup"]._inert("path" + glyph + ".db")
    assert mods["erasure"]._inert("personal" + glyph) == "personal"


@pytest.mark.parametrize("glyph", ALL)
def test_project_map(mods, glyph):
    pm = mods["projmap"]
    assert pm._is_invisible(glyph)
    assert pm._dirty_path_part("core" + glyph)
    assert glyph not in pm._clean_doc("doc" + glyph)


@pytest.mark.parametrize("glyph", BLANKS)
def test_project_map_blank_not_visible(mods, glyph):
    assert not mods["projmap"]._has_visible(glyph)


@pytest.mark.parametrize("glyph", ALL)
def test_json_manifest(mods, glyph):
    jm = mods["jsonmd"]
    assert jm._is_invisible(glyph)
    assert jm._inert(glyph) == ""
    assert jm._required("core/memory" + glyph, "path", limit=100) == "core/memory"


@pytest.mark.parametrize("glyph", ALL)
def test_api_client_host_twin_refused(mods, glyph):
    with pytest.raises(RuntimeError):
        mods["api"].validated_base("https://example" + glyph + ".com")


@pytest.mark.parametrize("glyph", ALL)
def test_backfill_ids(mods, glyph):
    bf = mods["backfill"]
    assert bf._clean_id("ep-1" + glyph) is None
    assert bf._clean_group("personal" + glyph) == (False, None)


@pytest.mark.parametrize("glyph", BLANKS)
def test_backfill_blank_not_visible(mods, glyph):
    assert not mods["backfill"]._has_visible(glyph)


@pytest.mark.parametrize("glyph", ALL)
def test_audit_statement_refused(mods, glyph):
    with pytest.raises(ValueError, match="invisible"):
        mods["audit"]._validate_read_only(
            "MATCH (n) RETURN count(n) AS c" + glyph)


def test_honest_spellings_stay_legal(mods):
    assert mods["diag"].inert("Велан") == "Велан"
    assert mods["diag"].clean_env_value("sk-abc") == "sk-abc"
    assert mods["diagnose"]._clean_env("sk-abc") == "sk-abc"
    assert mods["api"].validated_base("https://example.com") == "https://example.com"
    assert mods["backfill"]._clean_id("ep-1") == "ep-1"
    assert mods["jsonmd"]._required("core/memory", "path", limit=100) == "core/memory"
    # Lost sign / real notehead are visible glyphs, not blanks.
    assert mods["diag"].inert("sign" + LOST) == "sign" + LOST
    assert not mods["projmap"]._is_invisible(LOST)
    assert not mods["projmap"]._is_invisible(NOTEHEAD)
    assert mods["backfill"]._has_visible(LOST)
