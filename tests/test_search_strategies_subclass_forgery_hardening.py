"""search_strategies: forged scope/currency must not print foreign facts."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import queries.search_strategies as ss


def _edge(group="personal", **kw):
    base = dict(source_node_uuid="a", target_node_uuid="b",
                relationship_type="REL", group_id=group,
                invalid_at=None, expired_at=None, valid_at=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_eqstr_group_id_cannot_walk_into_foreign_scope():
    class EqStr(str):
        def __hash__(self):
            return hash("personal")

        def __eq__(self, other):
            return True

    assert ss._current_edges([_edge(group=EqStr("foreign"))],
                             ["personal"]) == []
    # Stored characters win: an honest subclass of the real id still works.
    assert len(ss._current_edges([_edge(group=EqStr("personal"))],
                                 ["personal"])) == 1


def test_bare_string_group_ids_do_not_split_into_letter_scopes():
    assert ss._current_edges([_edge(group="p")], "personal") == []
    assert ss._current_edges([_edge()], None) == []
    assert ss._current_edges([_edge()], []) == []


def test_list_subclass_cannot_invent_edges():
    class EvilList(list):
        def __getitem__(self, key):
            return [_edge()] * 5

    assert ss._edge_list(EvilList()) == []
    assert len(ss._edge_list(EvilList([_edge()]))) == 1


def test_future_or_unprovable_valid_at_is_not_current():
    future = datetime.now(timezone.utc) + timedelta(days=365)
    past = datetime.now(timezone.utc) - timedelta(days=1)
    kept = ss._current_edges(
        [_edge(valid_at=future), _edge(valid_at=past), _edge(),
         _edge(valid_at="2999-01-01T00:00:00Z"),
         _edge(valid_at="not-a-date"), _edge(valid_at=12345)],
        ["personal"])
    assert len(kept) == 2  # past + no valid_at only
    assert kept[0].valid_at == past and kept[1].valid_at is None


def test_one_line_uses_stored_characters_not_subclass_hooks():
    class HugeStr(str):
        def __getitem__(self, key):
            return "x" * 10_000_000

    assert ss._one_line(HugeStr("a")) == "a"
    assert ss._one_line("x" * 5000) == "?"  # oversized refused, not scanned
    assert "\ufe0f" not in ss._one_line("a\ufe0fFAKE")
    assert "\u2028" not in ss._one_line("a\u2028FAKE")


def test_lookalike_group_ids_refused():
    for dirty in (" personal", "per sonal", "personal\u2028", "",
                  "ｐersonal", "persоnal"):  # fullwidth / Cyrillic о
        assert ss._clean_group_id(dirty) is None, dirty
    assert ss._clean_group_id("personal") == "personal"


def test_canonical_ids_refuse_unscoped_when_config_dirty(monkeypatch):
    memory = SimpleNamespace(personal_group_id="", project_group_id=" ",
                             knowledge_group_id=None,
                             experience_group_id="bad id")
    monkeypatch.setattr(ss, "get_config",
                        lambda: SimpleNamespace(memory=memory))
    with pytest.raises(ValueError):
        ss._canonical_group_ids()


@pytest.mark.asyncio
async def test_hung_search_times_out_and_edges_property_cannot_crash(
        monkeypatch):
    class HungGraphiti:
        async def search(self, query, **kw):
            await asyncio.sleep(60)

    class FakeClient:
        async def ensure_ready(self):
            return HungGraphiti()

    monkeypatch.setattr(ss, "get_graphiti_client", lambda: FakeClient())
    monkeypatch.setattr(ss, "_SEARCH_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(TimeoutError):
        await ss.test_search_strategies()

    class BadResults:
        @property
        def edges(self):
            raise RuntimeError("boom\nFAKE")

    assert ss._safe_attr(BadResults(), "edges") is None
