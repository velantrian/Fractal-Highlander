import hashlib
import json

import pytest

from core.provenance import build_provenance_record, provenance_id, text_digest


def _record(**overrides):
    kwargs = dict(kind="summary", source_ids=["e1"], activity="summarize",
                  agent="fractal:summary", payload="derived")
    kwargs.update(overrides)
    return build_provenance_record(**kwargs)


def test_agent_is_part_of_provenance_identity():
    # Same sources/activity/payload derived by a different agent is a
    # different provenance fact, not the same id with a swapped agent field.
    assert _record()["provenance_id"] != _record(agent="other-model")["provenance_id"]


def test_agentless_legacy_id_is_unchanged():
    canonical = json.dumps(
        {"kind": "summary", "activity": "summarize",
         "source_ids": ["e1", "e2"], "payload_digest": ""},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    expected = f"prov:summary:{hashlib.sha256(canonical.encode()).hexdigest()}"
    assert provenance_id(kind="summary", source_ids=["e2", "e1"],
                         activity="summarize") == expected


def test_bare_string_or_dict_source_ids_rejected_not_split():
    # "episode-1" used to attest sources ['-', '1', 'd', 'e', ...].
    with pytest.raises(TypeError):
        _record(source_ids="episode-1")
    with pytest.raises(TypeError):
        _record(source_ids={"e1": 1})
    with pytest.raises(TypeError):
        _record(source_ids=[123, None, True])


def test_kind_is_normalised_and_cannot_forge_id_segments():
    assert (provenance_id(kind=" Summary ", source_ids=["e1"], activity="s")
            == provenance_id(kind="summary", source_ids=["e1"], activity="s"))
    with pytest.raises(ValueError):
        provenance_id(kind="summary:evil", source_ids=["e1"], activity="s")
    record = _record(kind=" Summary ", activity=" summarize ", agent=" fractal:summary ")
    assert (record["kind"], record["activity"], record["agent"]) == (
        "summary", "summarize", "fractal:summary")


def test_empty_or_control_agent_and_bad_digest_rejected():
    with pytest.raises(ValueError):
        _record(agent="  ")
    with pytest.raises(ValueError):
        _record(agent="fractal\nsummary")
    with pytest.raises(ValueError):
        provenance_id(kind="summary", source_ids=["e1"], activity="s",
                      payload_digest="not-a-digest")


def test_empty_payload_is_distinct_from_absent_payload():
    empty = _record(payload="")
    absent = _record(payload=None)
    assert empty["payload_sha256"] == text_digest("")
    assert absent["payload_sha256"] is None
    assert empty["provenance_id"] != absent["provenance_id"]


def test_text_digest_rejects_non_text_and_lone_surrogates():
    with pytest.raises(TypeError):
        text_digest(b"bytes")
    with pytest.raises(ValueError):
        text_digest("bad\ud800")
