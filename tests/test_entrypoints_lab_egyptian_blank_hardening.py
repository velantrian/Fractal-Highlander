"""Egyptian blank / format-Mn twins in entrypoints, benchmark, lab backends.

app/main/simple_chat_agent, benchmarks/benchmark and the LadybugDB+SQLite
lab backends (base/ladybug_adapter/sqlite_meta) kept pre-wave local blank
sets without Egyptian full/half blank U+13441/U+13442 (Lo) and musical
null notehead U+1D159 (So): "velan"+blank minted a twin app identifier,
blank alone attested visible content/entity/episode/run/backend identity,
"Ada"+blank a twin lab person (tombstone bypass spelling) and
"ladybug"+blank a twin ledger partition. Format-Mn (Mongolian FVS,
Egyptian mirror/damaged U+13440/U+13447-55, Khitan filler U+16FE4)
survived the same surfaces. Lost sign U+13443 / real notehead U+1D158 /
Велан / café stay legal.
"""
import importlib.util
import sys

import pytest
from tests.support.egyptian import LOST_SIGN

B, H, N = "\U00013441", "\U00013442", "\U0001d159"
F, M, K = "\u180b", "\U00013440", "\U00016fe4"
LOST, NOTE = LOST_SIGN, "\U0001d158"
BLANKS = [B, H, N]
FORMAT = [F, M, K, "\U00013447", "\U00013455"]
ALL = BLANKS + FORMAT


def _load_bench():
    spec = importlib.util.spec_from_file_location(
        "benchmark_entrypoints_probe", "benchmarks/benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("ch", ALL)
def test_app_identifier_and_label_twins(ch):
    import app
    assert app._clean_identifier("velan" + ch) is None
    assert app._clean_label("src" + ch) is None


@pytest.mark.parametrize("ch", BLANKS)
def test_app_blank_alone_not_visible(ch):
    import app
    assert not app._has_visible(ch)
    assert app._clean_identifier(ch) is None


def test_app_honest_stays_legal():
    import app
    assert app._clean_identifier("Велан") == "Велан"
    assert app._clean_identifier("x" + LOST) == "x" + LOST
    assert app._has_visible("café")


@pytest.mark.parametrize("ch", ALL)
def test_main_entity_twins(ch):
    import argparse

    import main
    assert main._has_control_or_format("Atlas" + ch)
    with pytest.raises(argparse.ArgumentTypeError):
        main._entity_arg("Atlas" + ch)


@pytest.mark.parametrize("ch", BLANKS)
def test_main_blank_alone_no_identity(ch):
    import main
    assert not main._has_visible_identity(ch)


def test_main_honest_stays_legal():
    import main
    assert main._entity_arg("Велан") == "Велан"
    assert main._has_visible_identity(LOST)
    assert main._has_visible_identity(NOTE)


@pytest.mark.parametrize("ch", ALL)
def test_simple_chat_episode_twins(ch):
    import simple_chat_agent as sca
    assert sca._is_invisible(ch)
    assert sca._clean_episode_uuid("ep-1" + ch) is None


@pytest.mark.parametrize("ch", BLANKS)
def test_simple_chat_blank_alone_not_visible(ch):
    import simple_chat_agent as sca
    assert not sca._has_visible(ch)


def test_simple_chat_honest_stays_legal():
    import simple_chat_agent as sca
    assert sca._clean_episode_uuid("ep-1") == "ep-1"
    assert sca._has_visible("Велан")


@pytest.mark.parametrize("ch", ALL)
def test_benchmark_run_id_twins(ch):
    bench = _load_bench()
    assert bench._is_dirty_label("run-1" + ch)
    with pytest.raises(ValueError):
        bench._clean_run_id("run-1" + ch)


@pytest.mark.parametrize("ch", BLANKS)
def test_benchmark_blank_alone_no_base(ch):
    assert not _load_bench()._has_visible_base(ch)


def test_benchmark_honest_stays_legal():
    bench = _load_bench()
    assert bench._clean_run_id("run-1") == "run-1"
    assert bench._has_visible_base(LOST)


@pytest.mark.parametrize("ch", ALL)
def test_lab_base_field_twins(ch):
    from fractal_lab.backends import base
    assert base._is_invisible(ch)
    with pytest.raises(ValueError):
        base._clean_field("ladybug" + ch, name="name", cap=64)
    with pytest.raises(ValueError):
        base._clean_field("note " + ch, name="notes", cap=64, prose=True)


@pytest.mark.parametrize("ch", BLANKS)
def test_lab_base_blank_alone_no_base(ch):
    from fractal_lab.backends import base
    assert not base._has_visible_base(ch)


def test_lab_base_honest_stays_legal():
    from fractal_lab.backends import base
    assert base._clean_field("ladybug", name="name", cap=64) == "ladybug"
    assert base._has_visible_base(LOST)


@pytest.mark.parametrize("ch", ALL)
def test_ladybug_person_twins(ch):
    from fractal_lab.backends import ladybug_adapter as la
    assert la._is_invisible(ch)
    with pytest.raises(ValueError):
        la.clean_person_name("Ada" + ch)


def test_ladybug_honest_stays_legal():
    from fractal_lab.backends import ladybug_adapter as la
    assert la.clean_person_name("Велан") == "Велан"
    assert la.clean_person_name("Ada" + LOST) == "Ada" + LOST


@pytest.mark.parametrize("ch", ALL)
def test_sqlite_label_twins(ch):
    from fractal_lab.backends import sqlite_meta as sm
    assert sm._is_invisible(ch)
    with pytest.raises(ValueError):
        sm._clean_label("ladybug" + ch, "backend")


@pytest.mark.parametrize("ch", BLANKS)
def test_sqlite_blank_alone_refused(ch):
    from fractal_lab.backends import sqlite_meta as sm
    with pytest.raises(ValueError):
        sm._clean_label(ch, "backend")


def test_sqlite_honest_stays_legal():
    from fractal_lab.backends import sqlite_meta as sm
    assert sm._clean_label("ladybug", "backend") == "ladybug"
    assert sm._clean_label("x" + NOTE, "backend") == "x" + NOTE
