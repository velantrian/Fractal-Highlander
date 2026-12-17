"""EQ/ET/EU: MCP echo/coercion, config look-alikes, doctor fake-ok.

Bidi/zero-width/surrogate identifiers rendered as one scope/model/tool
while partitioning as another; unhashable enum values crashed MCP into
internal errors; falsy mode coerced to success; the doctor accepted
True == 1 as a healthy Neo4j probe.
"""
import asyncio
import io
import sys

import pytest
from pydantic import ValidationError

from core.config import Config, DatabaseSettings, LLMSettings, MemorySettings
from core.memory_doctor import collect_memory_status
from core.model_policy import default_model_for_context, is_reasoning_model
from mcp_server import server as mcp

DIRTY = ["a\u202eb", "a\u200bb", "a\ud800b", "a\u2028b", "a\x7fb"]


def _call(name, arguments, req_id=1):
    # Lifecycle: tools/call only after initialize (no leaked session state).
    asyncio.run(mcp.handle({"id": 0, "method": "initialize", "params": {}}))
    return asyncio.run(mcp.handle({
        "id": req_id, "method": "tools/call",
        "params": {"name": name, "arguments": arguments}}))


def test_mcp_enum_dirty_types_are_bad_request_not_internal():
    for mode in (["success"], "", 0, False, {"m": 1}):
        out = _call("memory.search_experience", {"mode": mode})
        assert "mode must be" in out["error"]["message"], mode
    out = _call("memory.remember", {"text": "hi", "memory_type": ["knowledge"]})
    assert "invalid memory_type" in out["error"]["message"]


def test_mcp_no_unbounded_or_dirty_echo():
    out = _call("evil\nname\u202e" + "B" * 5000, {})
    assert out["error"]["code"] == -32602
    assert "evil" not in str(out) and len(str(out)) < 300
    out = _call("no.such.tool", {})
    assert out["error"]["message"] == "Unknown tool"
    out = asyncio.run(mcp.handle(
        {"id": "x\u202e" + "A" * 5000, "method": "ping"}))
    assert out["id"] is None and out["error"]["code"] == -32600
    out = asyncio.run(mcp.handle(
        {"id": 2, "method": "initialize",
         "params": {"protocolVersion": "2024\u202e-11"}}))
    assert out["result"]["protocolVersion"] == "2024-11-05"


def test_mcp_clean_str_rejects_lookalikes_and_surrogates():
    for value in DIRTY:
        with pytest.raises(mcp._BadRequest):
            mcp._clean_str(value, "uuid", max_chars=200, single_line=True)
    with pytest.raises(mcp._BadRequest):  # surrogate even in free text
        mcp._clean_str("text \ud800", "text", max_chars=200)
    assert mcp._clean_str("обычный текст", "text", max_chars=200)


def test_mcp_write_survives_stored_surrogate(monkeypatch):
    buffer = io.BytesIO()

    class _Stdout:
        pass

    fake = _Stdout()
    fake.buffer = buffer
    monkeypatch.setattr(sys, "stdout", fake)
    monkeypatch.setattr(mcp, "_framing_mode", "ndjson")
    mcp._write({"text": "stored \ud800 value"})  # must not raise
    assert b"stored" in buffer.getvalue()


def test_config_rejects_lookalike_identifiers_and_dirty_secrets():
    for value in DIRTY:
        with pytest.raises(ValidationError):
            MemorySettings(PERSONAL_GROUP_ID=value, _env_file=None)
        with pytest.raises(ValidationError):
            LLMSettings(OPENAI_MODEL=value, _env_file=None)
        with pytest.raises(ValidationError):
            DatabaseSettings(NEO4J_USER=value, _env_file=None)
    with pytest.raises(ValidationError):
        DatabaseSettings(NEO4J_PASSWORD="pw\ninjected", _env_file=None)
    with pytest.raises(ValidationError):
        LLMSettings(OPENAI_API_KEY="k" * 5000, _env_file=None)
    # Passphrase spaces stay legitimate; empty secret stays reportable.
    assert DatabaseSettings(
        NEO4J_PASSWORD="two words", _env_file=None).neo4j_password.get_secret_value() == "two words"


def test_config_validate_rechecks_mutated_fields(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    for var in ("NEO4J_USER", "NEO4J_PASSWORD", "OPENAI_API_KEY"):
        monkeypatch.setenv(var, "x")
    config = Config()
    assert config.validate() == []
    config.db.neo4j_uri = 123
    config.llm.openai_api_key = "   "
    errors = config.validate()
    assert "NEO4J_URI is required" in errors
    assert "OPENAI_API_KEY is required" in errors


def test_model_policy_dirty_identifiers_raise_not_reroute():
    for value in DIRTY:
        with pytest.raises(ValueError):
            default_model_for_context("summary" + value)
        with pytest.raises(ValueError):
            is_reasoning_model("gpt-5" + value)
    assert is_reasoning_model("openai/gpt-5.6-terra")
    assert default_model_for_context("summary")


class _Res:
    def __init__(self, records):
        self.records = records


def _doctor(records):
    class _Driver:
        async def execute_query(self, query):
            return _Res(records)

    class _G:
        driver = _Driver()

    return asyncio.run(collect_memory_status(_G()))


def test_doctor_bool_and_garbage_do_not_fake_neo4j_ok():
    for records in ([{"ok": True}], [{"ok": 1.0}], [{"ok": "1"}], [],
                    "records-as-string", [None], [{"nope": 1}]):
        status = _doctor(records)
        neo4j = [c for c in status["checks"] if c["name"] == "neo4j"][0]
        assert neo4j["status"] == "error", records
    status = _doctor([{"ok": 1}])
    neo4j = [c for c in status["checks"] if c["name"] == "neo4j"][0]
    assert neo4j["status"] == "ok"
    # Report details are inert bounded text, never raw operator strings.
    for check in status["checks"]:
        assert "\u202e" not in str(check) and "\n" not in str(check.get("details"))
