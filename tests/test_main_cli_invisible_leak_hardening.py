"""CLI invisible-twin / error-leak hardening for main.py (2026-12-15).

Probes before the fix: entity "Ada"+U+E000 (private use), +U+FDD0
(noncharacter), +braille-blank, invisible-only and combining-only
entities, NFD "cafe\\u0301", NBSP-inside and padded entities all parsed
and would miss/shadow the honest entity; --hours accepted Arabic-Indic
and fullwidth digits, underscores and padding (logged command != number
that ran, purge-days included); _safe_error_message leaked
password=/api_key:/Bearer/query-token/Authorization-Basic values, kept
bidi overrides, and scanned a 10M-char message whole (~1.5s);
KeyError/AttributeError escaped main() as a raw traceback carrying
credential text; consolidate-preview accepted NaN constants and
duplicate keys, and stat-then-read could hang on a swapped FIFO or
read past the cap if the file grew.
"""

import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

import main as cli


def _parse(argv):
    return cli.build_parser().parse_args(argv)


@pytest.mark.parametrize(
    "entity",
    [
        "Ada\ue000",  # private use
        "Ada\ufdd0",  # noncharacter
        "Ada\u2800",  # braille blank
        "Ada\u3164",  # Hangul filler
        "Ada\u00ad",  # soft hyphen (Cf)
        "Ada\U000e0041",  # tag character (Cf)
        "\u2800\u3164",  # invisible only
        "\u0301",  # combining mark only
        "cafe\u0301",  # NFD twin of café
        "Ada\u00a0Lovelace",  # NBSP spacing twin
        "  Ada  ",  # padded
        "Ａｄａ",  # fullwidth twin
    ],
)
def test_invisible_or_twin_entity_refused_at_parse(entity):
    with pytest.raises(SystemExit) as exc:
        _parse(["context", entity])
    assert exc.value.code == 2


@pytest.mark.parametrize("entity", ["Велан", "café", "Ada Lovelace", "й", "🌿"])
def test_honest_entity_still_parses(entity):
    assert _parse(["context", entity]).entity == entity


@pytest.mark.parametrize(
    "argv",
    [
        ["l1", "--hours", "٢٤"],  # Arabic-Indic digits
        ["l1", "--hours", "２４"],  # fullwidth digits
        ["l1", "--hours", "1_0"],  # underscore literal
        ["l1", "--hours", " 24 "],  # padded
        ["l1", "--hours", "+24"],
        ["dedupe-episodes", "--apply", "--purge-deleted-days", "٣٠"],
        ["memory-promote-explain", "--relevance", "1_0"],
        ["memory-promote-explain", "--relevance", "١.٥"],
        ["memory-promote-explain", "--relevance", " 0.5"],
    ],
)
def test_numeric_twins_refused_at_parse(argv):
    with pytest.raises(SystemExit) as exc:
        _parse(argv)
    assert exc.value.code == 2


def test_honest_numbers_still_parse():
    assert _parse(["l1", "--hours", "24"]).hours == 24
    assert _parse(["memory-promote-explain", "--relevance", "-0.5"]).relevance == -0.5
    assert _parse(["memory-promote-explain", "--relevance", "1e-3"]).relevance == 0.001


@pytest.mark.parametrize(
    "message,secret",
    [
        ("connect password=hunter2 failed", "hunter2"),
        ("api_key: sk-abc123 rejected", "sk-abc123"),
        ("Bearer abc.def.ghi expired", "abc.def.ghi"),
        ("GET https://x.test/?token=sekret&a=1", "sekret"),
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("bolt://user:s3cret@db.internal:7687 down", "s3cret"),
    ],
)
def test_safe_error_message_redacts_secret_forms(message, secret):
    out = cli._safe_error_message(RuntimeError(message))
    assert secret not in out
    assert "\n" not in out


def test_safe_error_message_neutralises_bidi_and_bounds_scan():
    out = cli._safe_error_message(RuntimeError("bad\u202ename\u2066x"))
    assert "\u202e" not in out and "\u2066" not in out
    start = time.monotonic()
    cli._safe_error_message(RuntimeError("a " * 5_000_000))
    assert time.monotonic() - start < 0.5


@pytest.mark.parametrize(
    "exc",
    [
        KeyError("bolt://user:s3cret@host"),
        AttributeError("password=hunter2"),
        IndexError("boom"),
        ZeroDivisionError("boom"),
    ],
)
def test_main_never_dumps_raw_traceback(monkeypatch, capsys, exc):
    async def fail(_args):
        raise exc

    monkeypatch.setattr(
        cli, "build_parser", lambda: SimpleNamespace(parse_args=lambda: SimpleNamespace(func=fail))
    )
    monkeypatch.setattr(sys, "argv", ["main.py", "setup"])
    with pytest.raises(SystemExit) as raised:
        cli.main()
    assert raised.value.code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "s3cret" not in err and "hunter2" not in err
    assert err.count("\n") == 1


def test_l1_invisible_query_refused_before_connecting(monkeypatch):
    async def boom():
        raise AssertionError("must not connect")

    monkeypatch.setattr(cli, "ensure_graphiti", boom)
    for query in ["\u2800\u3164", "", "   ", "Ada\ue000"]:
        with pytest.raises(SystemExit, match="--query"):
            asyncio.run(cli.cmd_l1(SimpleNamespace(query=query, hours=24)))


@pytest.mark.parametrize(
    "payload",
    ['[{"x": NaN}]', '[{"x": Infinity}]', '{"candidates": [], "candidates": [{"a": 1}]}'],
)
def test_consolidate_preview_refuses_non_json_and_duplicate_keys(tmp_path, payload):
    path = tmp_path / "candidates.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing"):
        asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(path))))


def test_consolidate_preview_too_many_candidates_is_clean_refusal(tmp_path):
    path = tmp_path / "many.json"
    path.write_text(json.dumps([{"text": "t"}] * 200_000), encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing"):
        asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(path))))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFO on this platform")
def test_consolidate_preview_fifo_refused_without_hanging(tmp_path):
    fifo = tmp_path / "candidates.json"
    os.mkfifo(fifo)
    with pytest.raises(SystemExit, match="not a regular file"):
        asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(fifo))))


def test_consolidate_preview_valid_payload_still_works(tmp_path, capsys):
    path = tmp_path / "ok.json"
    path.write_text(json.dumps([{"uuid": "u1", "origin_class": "owner"}]), encoding="utf-8")
    asyncio.run(cli.cmd_memory_consolidate_preview(SimpleNamespace(path=str(path))))
    assert json.loads(capsys.readouterr().out)["candidate_count"] == 1
