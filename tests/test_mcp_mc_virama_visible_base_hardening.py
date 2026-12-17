"""MCP boundary: Mc-virama invisible twins and punctuation phantoms.

Mc-class viramas render as nothing after a base letter, so "uuid"+U+A9C0
minted a twin identity past the blank/category checks (the same twins
read_receipts/settlement already refuse). Punctuation/symbol-only values
("...", "$") counted P/S as visible and attested a phantom query, text,
uuid, group or tool name at the untrusted-agent boundary.
"""
import asyncio

import pytest

from mcp_server import server as s

MC_VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
              "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("suffix", MC_VIRAMAS)
def test_single_line_identity_refuses_mc_virama_twin(suffix):
    for field in ("uuid", "group_id", "task_type", "context_hash",
                  "source_description"):
        with pytest.raises(s._BadRequest):
            s._clean_str("abc" + suffix, field, max_chars=512, single_line=True)


@pytest.mark.parametrize("suffix", MC_VIRAMAS)
def test_echoed_id_and_tool_name_refuse_mc_virama_twin(suffix):
    out = asyncio.run(s.handle({"method": "ping", "id": "x" + suffix}))
    assert out["id"] is None and "error" in out
    out = asyncio.run(s.handle({
        "method": "tools/call", "id": 1,
        "params": {"name": "memory.delete" + suffix,
                   "arguments": {"uuid": "abc"}}}))
    assert "error" in out  # refused at the boundary, graph never touched


@pytest.mark.parametrize("suffix", ["\u20dd", "\ufe0f", "\U000e0100"])
def test_single_line_identity_refuses_me_and_variation_selector_twin(suffix):
    with pytest.raises(s._BadRequest):
        s._clean_str("abc" + suffix, "uuid", max_chars=512, single_line=True)


@pytest.mark.parametrize("value", ["...", "---", "___", "///", "$", "+", "=",
                                   "***", "…", "·"])
def test_punctuation_only_value_is_phantom(value):
    with pytest.raises(s._BadRequest):
        s._clean_str(value, "query", max_chars=10_000)
    with pytest.raises(s._BadRequest):
        s._clean_str(value, "text", max_chars=1_000_000)
    with pytest.raises(s._BadRequest):
        s._clean_str(value, "uuid", max_chars=512, single_line=True)


def test_phantom_delete_and_search_refused_before_graph():
    for name, args in (("memory.delete", {"uuid": "..."}),
                       ("memory.search_knowledge", {"query": "---"}),
                       ("memory.remember", {"text": "***"}),
                       ("memory.search_knowledge",
                        {"query": "память", "group_id": "///"})):
        out = asyncio.run(s.handle({
            "method": "tools/call", "id": 7,
            "params": {"name": name, "arguments": args}}))
        assert "error" in out, (name, args)


def test_honest_values_stay_legal():
    # Emoji presentation (VS after a symbol), visible Mc vowel sign,
    # Cyrillic, café, digits and $-amounts keep their visible base.
    assert s._clean_str("☀️", "group_id", max_chars=512, single_line=True) == "☀️"
    assert s._clean_str("😀", "query", max_chars=10_000) == "😀"
    assert s._clean_str("Велан café", "group_id", max_chars=512,
                        single_line=True) == "Велан café"
    assert s._clean_str("किताब", "query", max_chars=10_000) == "किताब"
    assert s._clean_str("$100", "query", max_chars=10_000) == "$100"
    assert s._clean_str("42", "uuid", max_chars=512, single_line=True) == "42"
    out = asyncio.run(s.handle({"method": "ping", "id": "Велан-1"}))
    assert out["result"] == {"ok": True}
