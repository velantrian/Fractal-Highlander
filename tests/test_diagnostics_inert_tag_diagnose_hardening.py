"""Diagnostics inert() tag/interlinear/blank twins + diagnose.py surface.

inert() is the shared report surface for operator scripts: tag
characters (U+E0000..U+E007F), interlinear annotation, object
replacement and enclosing/variation marks rendered invisibly, so a
stored "personal<tag>" line attested as the honest "personal" and
bounded() kept both as distinct keys. Combining-only text attested
as a visible line. diagnose.py printed the env user raw (log
forging), counted an invisible-only API key as set, and had no
timeout on provider/driver calls.
"""
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _diagnostics import bounded, inert  # noqa: E402

INVISIBLE = ["\U000e0041", "\U000e0073", "\ufff9", "\ufffa", "\ufffb",
             "\ufffc", "\u20dd", "\ufe0f", "\u180b", "\U000e0100"]


@pytest.mark.parametrize("ch", INVISIBLE)
def test_inert_invisible_twins_not_rendered_as_honest(ch):
    out = inert(f"per{ch}sonal")
    assert ch not in out
    assert out != "personal"  # visibly different, not a silent twin


@pytest.mark.parametrize("ch", INVISIBLE + ["\u0301", "\u093e"])
def test_inert_invisible_only_is_unknown(ch):
    assert inert(ch) == "?"
    assert inert(ch * 3) == "?"


def test_inert_honest_text_kept():
    assert inert("Велан") == "Велан"
    assert inert("cafe\u0301") == "café"  # NFD folds to NFC twin
    assert inert("café") == "café"
    assert inert("\u2764\ufe0f") == "\u2764"  # heart stays visible
    assert inert("!!!") == "!!!"
    assert inert("personal") == "personal"


def test_bounded_tag_twin_keys_collapse_visibly():
    out = bounded({"personal\U000e0073": 1, "personal": 2})
    # Suffix tag twin normalises to the honest rendering, so bounded()
    # must disambiguate (#2) instead of silently overwriting a field.
    assert len(out) == 2
    assert set(out.values()) == {1, 2}
    assert all("\U000e0073" not in key for key in out)
    assert bounded({"\u0301": 1}) == {"?": 1}
    assert bounded({"cafe\u0301": 1, "café": 2})["café"] in (1, 2)


def _diagnose():
    spec = importlib.util.spec_from_file_location(
        "diagnose_mod", SCRIPTS / "diagnose.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_diagnose_clean_env_visible_only():
    mod = _diagnose()
    assert mod._clean_env("sk-real") == "sk-real"
    assert mod._clean_env("  sk-real\n") == "sk-real"
    for bad in (None, "", "   ", "\u2800", "\ue000", "\U000e0073",
                "sk-real\u2800", "sk\U000e0073real", "\u0301", 123):
        assert mod._clean_env(bad) is None, repr(bad)


def test_diagnose_source_inert_and_bounded():
    src = (SCRIPTS / "diagnose.py").read_text(encoding="utf-8")
    assert "inert(user)" in src
    assert "(user={user})" not in src
    # bounded_await, not wait_for (2026-12-16 cancel-swallow probe):
    # embeddings/neo4j probe+close/graphiti ensure+add+delete
    assert src.count("bounded_await(") >= 5
    assert "asyncio.wait_for(" not in src
    assert "finally:" in src and "driver.close()" in src
