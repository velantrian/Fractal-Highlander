"""MCP boundary: invisible twins and duplicate-key frames must fail closed."""
import asyncio

import pytest

from mcp_server import server as s

INVISIBLE = ["\u2800", "\ue000", "\U000f0000", "\ufffc", "\u3164", "\u115f"]


@pytest.mark.parametrize("suffix", INVISIBLE)
def test_single_line_identity_refuses_invisible_twin(suffix):
    with pytest.raises(s._BadRequest):
        s._clean_str("abc" + suffix, "uuid", max_chars=512, single_line=True)


@pytest.mark.parametrize("value", ["cafe\u0301", "a\u00a0b", "ａｂｃ", "abc\u200d"])
def test_single_line_identity_refuses_unstable_spelling(value):
    with pytest.raises(s._BadRequest):
        s._clean_str(value, "group_id", max_chars=512, single_line=True)


def test_honest_labels_stay_legal():
    assert s._clean_str("Велан café 😀", "group_id", max_chars=512, single_line=True)
    assert s._clean_str("привет мир", "query", max_chars=10000)


@pytest.mark.parametrize("value", ["\u2800\ue000", "\u0301", "   \u2800"])
def test_invisible_only_query_refused(value):
    with pytest.raises(s._BadRequest):
        s._clean_str(value, "query", max_chars=10000)


def test_duplicate_keys_and_non_json_constants_refused():
    for raw in [b'{"hard":false,"hard":true}', b'{"a":{"x":1,"x":2}}',
                b'{"limit":NaN}', b'{"limit":Infinity}']:
        with pytest.raises(ValueError):
            s._loads(raw)
    assert s._loads(b'{"hard":false}') == {"hard": False}


def test_invisible_id_and_protocol_not_echoed():
    out = asyncio.run(s.handle({"method": "ping", "id": "x\u2800"}))
    assert out["id"] is None and "error" in out
    out = asyncio.run(s.handle({"method": "initialize", "id": 1,
                                "params": {"protocolVersion": "2024\ue000"}}))
    assert out["result"]["protocolVersion"] == "2024-11-05"
    out = asyncio.run(s.handle({"method": "ping", "id": "Велан-1"}))
    assert out["result"] == {"ok": True}
