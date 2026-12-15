"""CLI boundary hardening for main.py (DW-EA, 2026-12-15).

Probes before the fix: ``clear --conf CLEAR_ALL_MEMORY`` and
``dedupe-episodes --app`` were accepted via argparse abbreviation and went
straight to connecting; ``l1 --hours -5``, ``context ''`` and a bad
viz-export path connected to Neo4j before any validation;
``--purge-deleted-days`` without ``--apply`` was silently ignored; a
consolidate-preview file holding ``"str"``/``123`` crashed with a raw
AttributeError traceback, as did nan promotion signals and a missing file.
"""

import argparse
import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

import main as cli


def _parse(argv):
    return cli.build_parser().parse_args(argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["clear", "--conf", "CLEAR_ALL_MEMORY"],
        ["dedupe-episodes", "--app"],
        ["dedupe-entities", "--appl"],
        ["seed", "--with-searc"],
    ],
)
def test_abbreviated_flags_are_not_accepted(argv):
    with pytest.raises(SystemExit) as exc:
        _parse(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["l1", "--hours", "-5"],
        ["l1", "--hours", "0"],
        ["l1", "--hours", "999999999999"],
        ["l1", "--hours", "1.5"],
        ["dedupe-episodes", "--apply", "--purge-deleted-days", "-3"],
        ["memory-promote-explain", "--relevance", "nan"],
        ["memory-promote-explain", "--relevance", "inf"],
        ["memory-promote-explain", "--recall-count", "-1"],
        ["context", ""],
        ["context", "   "],
        ["l2", "bad\u202ename"],
        ["l3", "x" * 201],
    ],
)
def test_dirty_arguments_rejected_at_parse_time(argv):
    with pytest.raises(SystemExit) as exc:
        _parse(argv)
    assert exc.value.code == 2


def test_valid_arguments_still_parse():
    assert _parse(["l1", "--hours", "24"]).hours == 24
    assert _parse(["context", "Велан"]).entity == "Велан"
    assert _parse(["clear", "--confirm", "CLEAR_ALL_MEMORY"]).confirm == "CLEAR_ALL_MEMORY"


def test_purge_without_apply_refused_before_connecting(monkeypatch):
    async def boom():
        raise AssertionError("must not connect")

    monkeypatch.setattr(cli, "ensure_graphiti", boom)
    args = _parse(["dedupe-episodes", "--purge-deleted-days", "5"])
    with pytest.raises(SystemExit, match="only takes effect with --apply"):
        asyncio.run(cli.cmd_dedupe_episodes(args))


def test_viz_export_bad_path_refused_before_connecting(monkeypatch):
    async def boom():
        raise AssertionError("must not connect")

    monkeypatch.setattr(cli, "ensure_graphiti", boom)
    args = _parse(["viz-export", "--output", "  "])
    with pytest.raises(ValueError):
        asyncio.run(cli.cmd_viz_export(args))


def test_l1_oversized_query_refused_before_connecting(monkeypatch):
    async def boom():
        raise AssertionError("must not connect")

    monkeypatch.setattr(cli, "ensure_graphiti", boom)
    args = SimpleNamespace(query="x" * (cli._MAX_QUERY_CHARS + 1), hours=24)
    with pytest.raises(SystemExit, match="--query"):
        asyncio.run(cli.cmd_l1(args))


@pytest.mark.parametrize("payload", ['"just a string"', "123", "null", '{"candidates": "abc"}', "{broken"])
def test_consolidate_preview_dirty_payload_is_clean_refusal(tmp_path, payload):
    path = tmp_path / "candidates.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing"):
        asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(path))))


def test_consolidate_preview_oversized_and_missing(tmp_path):
    big = tmp_path / "big.json"
    with big.open("wb") as fh:
        fh.truncate(cli._MAX_CONSOLIDATE_BYTES + 1)
    with pytest.raises(SystemExit, match="exceeds"):
        asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(big))))
    with pytest.raises(SystemExit, match="not a regular file"):
        asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(tmp_path / "nope.json"))))


def test_consolidate_preview_valid_payload(tmp_path, capsys):
    path = tmp_path / "ok.json"
    path.write_text(json.dumps({"candidates": []}), encoding="utf-8")
    asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(path))))
    assert json.loads(capsys.readouterr().out) is not None


def test_main_reports_one_sanitised_line_no_traceback(monkeypatch, capsys):
    async def fail(_args):
        raise RuntimeError("connect bolt://user:s3cret@db.internal:7687 failed\nforged line")

    monkeypatch.setattr(
        cli, "build_parser", lambda: SimpleNamespace(parse_args=lambda: SimpleNamespace(func=fail))
    )
    monkeypatch.setattr(sys, "argv", ["main.py", "setup"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "s3cret" not in err
    assert "Traceback" not in err
    assert err.count("\n") == 1


def test_clear_confirmation_still_exact_and_offline(monkeypatch):
    async def boom():
        raise AssertionError("must not connect")

    monkeypatch.setattr(cli, "ensure_graphiti", boom)
    for confirm in ["clear_all_memory", " CLEAR_ALL_MEMORY ", "CLEAR_ALL_MEMORY\n"]:
        with pytest.raises(SystemExit, match="Refusing destructive clear"):
            asyncio.run(cli.cmd_clear(SimpleNamespace(confirm=confirm)))
