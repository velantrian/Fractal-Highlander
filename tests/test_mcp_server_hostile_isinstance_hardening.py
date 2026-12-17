"""Hostile/spoofed __class__ must not escape or attest via mcp_server.

Regression for the 2026-12-17 hostile-isinstance hardening of
mcp_server/server.py (_real_isinstance classifies by real type).
Probe: goal hidden_files/mcp-server-hostile-isinstance-probe-2026-12-17-0910.py
(HOLES=0/55 after the fix; the interrupted cycle never landed tests).
"""
import asyncio

import pytest

from mcp_server import server as srv

SECRET = "SECRET-MCP-HOSTILE-CLASS"


def hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return H()


def spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


@pytest.mark.parametrize("exc", EXCS)
def test_json_safe_hostile(exc):
    result = srv._json_safe(hostile(exc))
    assert isinstance(result, str) and SECRET not in result


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_int_hostile(exc):
    with pytest.raises(srv._BadRequest) as caught:
        srv._bounded_int(hostile(exc), default=10, minimum=1, maximum=50)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_clean_str_hostile(exc):
    with pytest.raises(srv._BadRequest) as caught:
        srv._clean_str(hostile(exc), "query", max_chars=100)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_tool_names_hostile(exc):
    with pytest.raises(srv._BadRequest):
        srv._tool_names({"available_tools": hostile(exc)}, "available_tools")


@pytest.mark.parametrize("exc", EXCS)
def test_memory_type_hostile(exc):
    with pytest.raises(srv._BadRequest):
        srv._memory_type({"memory_type": hostile(exc)}, default=None)


@pytest.mark.parametrize("exc", EXCS)
def test_validate_derivation_hostile(exc):
    # ReadReceiptRejected is the honest refusal; anything else escaping
    # (incl. the hostile BaseException itself) is a hole.
    with pytest.raises(Exception) as caught:
        srv._validate_derivation_shape({"derived_from": hostile(exc)})
    assert type(caught.value).__name__ == "ReadReceiptRejected"
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_reject_unknown_hostile_key(exc):
    with pytest.raises(srv._BadRequest):
        srv._reject_unknown_arguments("memory.delete", {hostile(exc): 1})


@pytest.mark.parametrize("exc", EXCS)
def test_handle_hostile_message(exc):
    result = asyncio.run(srv.handle(hostile(exc)))
    assert isinstance(result, dict) and "error" in result


@pytest.mark.parametrize("exc", EXCS)
def test_handle_hostile_req_id(exc):
    result = asyncio.run(srv.handle(
        {"id": hostile(exc), "method": "tools/list", "params": {}}))
    assert isinstance(result, dict) and "error" in result


@pytest.mark.parametrize("exc", EXCS)
def test_handle_hostile_method(exc):
    result = asyncio.run(srv.handle(
        {"id": 1, "method": hostile(exc), "params": {}}))
    assert isinstance(result, dict) and "error" in result


@pytest.mark.parametrize("exc", EXCS)
def test_handle_hostile_params(exc):
    result = asyncio.run(srv.handle(
        {"id": 1, "method": "tools/list", "params": hostile(exc)}))
    assert isinstance(result, dict) and "error" in result


@pytest.mark.parametrize("exc", EXCS)
def test_tool_call_hostile_args(exc):
    with pytest.raises(srv._BadRequest):
        asyncio.run(srv._tool_call("memory.delete", hostile(exc)))


@pytest.mark.parametrize("cls", [bool, str, dict, list, int, float])
def test_json_safe_spoof(cls):
    result = srv._json_safe(spoof(cls))
    assert isinstance(result, str) and SECRET not in result


@pytest.mark.parametrize("cls", [int, bool])
def test_bounded_int_spoof(cls):
    with pytest.raises(srv._BadRequest):
        srv._bounded_int(spoof(cls), default=10, minimum=1, maximum=50)


def test_clean_str_spoof():
    with pytest.raises(srv._BadRequest):
        srv._clean_str(spoof(str), "query", max_chars=100)


def test_tool_names_spoof():
    with pytest.raises(srv._BadRequest):
        srv._tool_names({"available_tools": spoof(list)}, "available_tools")


def test_handle_spoof_dict_message():
    result = asyncio.run(srv.handle(spoof(dict)))
    assert isinstance(result, dict) and "error" in result


def test_handle_spoof_str_req_id():
    result = asyncio.run(srv.handle(
        {"id": spoof(str), "method": "tools/list", "params": {}}))
    assert isinstance(result, dict) and "error" in result


def test_reject_unknown_spoof_str_key():
    with pytest.raises(srv._BadRequest):
        srv._reject_unknown_arguments("memory.delete", {spoof(str): 1})


class MyStr(str):
    pass


class MyList(list):
    pass


class MyDict(dict):
    pass


class MyInt(int):
    pass


class MyFloat(float):
    pass


def test_honest_clean_str_subclass():
    result = srv._clean_str(MyStr("  hello "), "query", max_chars=100)
    assert result == "hello" and type(result) is str


def test_honest_tool_names_subclass():
    assert srv._tool_names(
        {"available_tools": MyList(["a", "b"])}, "available_tools") == ["a", "b"]


def test_honest_bounded_int_subclasses():
    result = srv._bounded_int(MyInt(7), default=10, minimum=1, maximum=50)
    assert result == 7 and type(result) is int
    result = srv._bounded_int(MyFloat(7.0), default=10, minimum=1, maximum=50)
    assert result == 7 and type(result) is int


def test_honest_json_safe_containers():
    assert srv._json_safe(
        MyDict({"a": MyList([MyStr("x"), MyInt(3)])})) == {"a": ["x", 3]}


def test_honest_handle_dict_subclass_initialize():
    result = asyncio.run(srv.handle(MyDict(
        {"id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05"}})))
    assert isinstance(result, dict) and "result" in result
