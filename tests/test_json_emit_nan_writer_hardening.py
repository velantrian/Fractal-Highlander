"""Emitter parity for non-JSON constants in experience.writer.

Probe 2026-12-17: the parse side refuses NaN/Infinity everywhere
(test_json_constant_residual_hardening), but the writer's canonical
emitter used bare json.dumps, minting ``{"x":NaN}`` -- not JSON, and
refused by this project's own strict parsers on readback -- while
_json_digest attested it. Redaction maps non-finite floats to None
upstream (documented policy, unchanged); the emitter itself must
fail closed for any caller that did not pre-redact.
"""
import json

import pytest

from experience.writer import _canonical_json, _json_digest, canonical_tool_args

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("bad", NON_FINITE)
def test_canonical_json_refuses_non_finite(bad):
    with pytest.raises(ValueError):
        _canonical_json({"x": bad})


@pytest.mark.parametrize("bad", NON_FINITE)
def test_canonical_json_refuses_nested_non_finite(bad):
    with pytest.raises(ValueError):
        _canonical_json({"x": [1, {"y": bad}]})


@pytest.mark.parametrize("bad", NON_FINITE)
def test_json_digest_refuses_non_finite(bad):
    with pytest.raises(ValueError):
        _json_digest({"x": bad})


def test_canonical_json_finite_unchanged():
    assert _canonical_json({"x": 1.5, "y": [True, None, "NaN"]}) == \
        '{"x":1.5,"y":[true,null,"NaN"]}'
    assert json.loads(_canonical_json({"x": -0.0})) == {"x": -0.0}


def test_tool_args_redaction_policy_unchanged():
    # Documented redaction policy: non-finite floats sanitise to null
    # before encoding; finite values and the string "NaN" stay intact.
    assert canonical_tool_args({"x": float("nan")})[0] == '{"x":null}'
    assert canonical_tool_args({"x": float("inf")})[0] == '{"x":null}'
    assert canonical_tool_args({"x": 1.5})[0] == '{"x":1.5}'
    assert canonical_tool_args({"x": "NaN"})[0] == '{"x":"NaN"}'
