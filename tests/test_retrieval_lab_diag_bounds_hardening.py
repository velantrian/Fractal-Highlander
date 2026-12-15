"""Bounded scans / invisible identity / honest eval (2026-12-15).

Probes: endless duplicate/empty tool names, patterns, driver rows and eval
cases were consumed whole before any cap fired; surrogate/bidi/homoglyph
identities minted parallel lab records (surrogate notes crashed sqlite);
an eval case with no required collections reported perfect shape 1.0;
diagnostics caps accepted bool/negative and duplicate inert keys silently
overwrote fields.
"""
import itertools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _diagnostics import bounded, inert, print_records  # noqa: E402
from core.graphrag_policy import RetrievalMode  # noqa: E402
from eval.retrieval_eval import EvalCase, evaluate_case, evaluate_suite  # noqa: E402
from experience.retrieval import (  # noqa: E402
    _normalized_names,
    _recorded_required_tools,
    _rows,
    _run_id_key,
    filter_success_patterns_for_environment,
)
from fractal_lab.backends.ladybug_adapter import LadybugAdapter, clean_person_name  # noqa: E402
from fractal_lab.backends.sqlite_meta import SqliteLabMeta  # noqa: E402


def test_tool_name_scans_are_bounded():
    with pytest.raises(ValueError):
        _normalized_names(itertools.repeat(""))
    with pytest.raises(ValueError):
        _normalized_names(itertools.repeat("tool"))
    # Recorded provenance fails closed (unknown), never hangs.
    assert _recorded_required_tools({"tools": itertools.repeat("tool")}) == (set(), False)
    with pytest.raises(ValueError):
        filter_success_patterns_for_environment(itertools.repeat({"tools": ["t"]}))


def test_driver_rows_bounded_and_run_id_variants_one_identity():
    class Result:
        records = itertools.repeat({"run_id": "x"})

    assert len(_rows(Result())) == 10_000
    assert _run_id_key({"run_id": " AbC "}) == _run_id_key({"run_id": "abc\u200b"})
    assert _run_id_key({"run_id": 123}) is None
    assert _run_id_key({"run_id": "\u200b"}) is None


def test_eval_suite_bounded_and_empty_required_not_perfect():
    case = EvalCase("x", "What did I decide?", RetrievalMode.LOCAL, ("episodes",))
    consumed = 0

    def endless():
        nonlocal consumed
        while True:
            consumed += 1
            yield case

    with pytest.raises(ValueError):
        evaluate_suite(endless())
    assert consumed == 1001
    with pytest.raises(ValueError):
        evaluate_suite(None)
    with pytest.raises(ValueError):
        EvalCase("y", "q?", RetrievalMode.LOCAL, ())
    with pytest.raises(ValueError):
        evaluate_case(case, "auto\u202e")
    with pytest.raises(ValueError):
        evaluate_case(case, "x" * 100)


def test_lab_identities_reject_invisible_and_homoglyph(tmp_path):
    for bad in ("Ada\ud800", "A\u2028da", "Аda", "Ada\u200b"):
        with pytest.raises(ValueError):
            clean_person_name(bad)
    assert clean_person_name("Анна Maria") == "Анна Maria"  # separate tokens ok
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        for backend, note in (("Аda", "ok"), ("ok", "bad\ud800"),
                              ("ok", "spoof\u202egnp"), ("ok", "zwsp\u200b")):
            with pytest.raises(ValueError):
                meta.record_run(backend, "success", note)
        assert meta.record_run("ladybug", "success", "line1\nline2") == 1
    with pytest.raises(ValueError):
        SqliteLabMeta(tmp_path / "bad\ud800.db")
    with pytest.raises(ValueError):
        LadybugAdapter(tmp_path / "bad\ud800.db")
    adapter = LadybugAdapter(tmp_path / "q.db")
    for query, params in (("MATCH (n) RETURN n\ud800", None),
                          ("x" * 100_001, None),
                          ("MATCH (n) RETURN n", {"a\u200b": 1}),
                          ("MATCH (n) RETURN n", {"a": "v\ud800"})):
        with pytest.raises(ValueError):
            adapter.execute(query, params)


def test_diagnostics_caps_and_duplicate_keys(capsys):
    for bad in (-1, True, "20", 10_001):
        with pytest.raises(ValueError):
            inert("abcdef", max_len=bad)
        with pytest.raises(ValueError):
            bounded({"a": 1}, max_items=bad)
    assert bounded({"a\nb": 1, "a b": 2}) == {"a b": 1, "a b#2": 2}
    print_records(itertools.repeat({"a": 1}), max_rows=3)
    out = capsys.readouterr().out
    assert out.count("{'a': 1}") == 3 and "more rows" in out
    with pytest.raises(TypeError):
        print_records("abc")
    assert len(inert("x" * 100_000)) <= 201
