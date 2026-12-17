"""Chat persistence path/bracket look-alikes + self-reference hardening.

identity/instance/authorship/erasure refuse the central
IDENTIFIER_PATH_BRACKET_LOOKALIKES registry plus ASCII /\\[], but
chat_persistence._require_id checked neither: "owner/admin",
"[owner]" and all 58 look-alike glyphs (116/116 placements) minted
path-like / rendered-header chat identities. A turn could also name
itself as its own recall source (cyclic lineage), a summary could
list itself among its sources, and mark_turns_summarized accepted
the summary uuid inside turn_uuids. Fake driver only.
"""
import asyncio

import pytest

from core import chat_persistence as cp
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records or []
        self.calls = []

    async def execute_query(self, cypher, **kw):
        self.calls.append((cypher, kw))
        return _Res(self.records)


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def run(coro):
    return asyncio.run(coro)


BAD_IDS = (
    ["owner/admin", "owner\\admin", "[owner]", "owner]", "[owner", "a/b"]
    + [f"owner{ch}admin" for ch in sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)]
    + [f"{ch}owner" for ch in sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)]
)


@pytest.mark.parametrize("bad", BAD_IDS)
def test_path_bracket_user_refused_before_write(bad):
    g = _G([{"turn_index": 1}])
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, bad, "c1"))
    assert g.driver.calls == []


@pytest.mark.parametrize("bad", BAD_IDS)
def test_path_bracket_conversation_refused_before_read(bad):
    g = _G([{"turn_count": 1}])
    with pytest.raises(ValueError):
        run(cp.get_conversation_turn_count(g, "u1", bad))
    assert g.driver.calls == []


def _turn_meta(**over):
    meta = {
        "episode_kind": "chat_turn", "conversation_id": "c1",
        "turn_index": 1, "is_correction": False, "summarized": False,
        "recall_derived": True, "recall_context_sha256": "a" * 64,
        "recall_query_sha256": None, "recall_source_ids": ["src1"],
        "recall_guard_authoritative": False,
    }
    meta.update(over)
    return meta


def _summary_meta(**over):
    sources = [f"s{i}" for i in range(10)]
    meta = {
        "episode_kind": "chat_summary", "conversation_id": "c1",
        "covers_turns": "1-10", "summarized_turns": list(sources),
        "provenance_id": "p1",
        "provenance_activity": "chat_summary_synthesis",
        "provenance_agent": "fractal:summary",
        "payload_sha256": "b" * 64, "derived_source_ids": list(sources),
    }
    meta.update(over)
    return meta


def test_turn_cannot_be_its_own_recall_source():
    g = _G([{"uuid": "ep1"}])
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(
            g, episode_uuid="ep1", user_id="u1", group_id="g1",
            expected_state=(0, False),
            metadata=_turn_meta(recall_source_ids=["src1", "ep1"])))
    assert g.driver.calls == []


def test_summary_cannot_list_itself_as_source():
    sources = [f"s{i}" for i in range(9)] + ["ep1"]
    g = _G([{"uuid": "ep1"}])
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(
            g, episode_uuid="ep1", user_id="u1", group_id="g1",
            expected_state=(0, False),
            metadata=_summary_meta(summarized_turns=list(sources),
                                   derived_source_ids=list(sources))))
    assert g.driver.calls == []


def test_mark_turns_refuses_summary_inside_turns():
    g = _G([{"updated": 1}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(
            g, turn_uuids=["t1", "sum1"], summary_uuid="sum1"))
    assert g.driver.calls == []


def test_honest_ids_still_legal():
    for good in ("velan", "caf\u00e9", "\u0432\u0435\u043b\u0430\u043d",
                 "fractal:summary", "user@example.com", "a-b_c.d+e",
                 "(owner)", "\u00abowner\u00bb", "$100"):
        assert cp._require_id(good, "user_id") == good


def test_honest_turn_finalize_still_admitted(monkeypatch):
    async def fake_ensure(g):
        return None
    monkeypatch.setattr(cp, "ensure_erasure_constraints", fake_ensure)
    g = _G([{"uuid": "ep1"}])
    run(cp.finalize_chat_episode(
        g, episode_uuid="ep1", user_id="u1", group_id="g1",
        expected_state=(0, False), metadata=_turn_meta()))
    assert len(g.driver.calls) == 1
