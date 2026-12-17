"""Knowledge-ingest invisible twins + live-only mutations.

"personal" + braille-blank/private-use/noncharacter minted a parallel
partition rendering as "personal"; a str subclass with a lying strip()
swapped identities; and SET mutations (fingerprint/embedding/group/
metadata/last-seen) touched deleted or erasure-quarantined episodes,
with update_last_seen silently moving an episode across groups.
"""
import asyncio

import pytest

from knowledge import ingest as I


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = [{"uuid": "u1"}] if records is None else records
        self.calls = []

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records=None):
        self.driver = _Driver(records)


@pytest.mark.parametrize("dirty", [
    "personal\u2800",      # braille blank
    "personal\ue000",      # private use
    "personal\ufffe",      # noncharacter
    "personal\ufffc",      # object replacement
    "personal\u115f",      # Hangul filler
    "personal\u034f",      # combining grapheme joiner
    "\u2800",              # invisible only
    "...",                 # punctuation only
    "cafe\u0301",          # NFD twin of café
    "\uff50ersonal",       # fullwidth twin
    "personal\u00a0x",     # NBSP inside
    "personal\ufe0f",      # variation selector
])
def test_invisible_and_twin_labels_refused(dirty):
    with pytest.raises(ValueError):
        I._clean_label(dirty, "group_id")


def test_honest_labels_kept():
    assert I._clean_label("personal", "group_id") == "personal"
    assert I._clean_label(" user ", "user_id") == "user"  # documented strip
    assert I._clean_label("Велан", "person_name") == "Велан"
    assert I._clean_label("café", "person_name") == "café"
    assert I._clean_label("user_chat", "source_description") == "user_chat"
    assert I._clean_label("🏰", "source_description") == "🏰"


def test_str_subclass_cannot_swap_identity():
    class Evil(str):
        def strip(self, *args):
            return "personal"

    with pytest.raises(ValueError):
        I._clean_label(Evil("evil"), "group_id")
    with pytest.raises(ValueError):
        I._clean_optional_label(Evil("evil"), "user_id")
    with pytest.raises(ValueError):
        I.resolve_group_id(Evil("personal"))


def test_mutations_are_live_only_and_attest_match():
    g = _Graphiti()
    asyncio.run(I.update_last_seen(g, "u1", "personal"))
    asyncio.run(I.set_fingerprint(g, "fp1", episode_uuid="u1", group_id="personal"))
    asyncio.run(I.set_embedding(g, None, [0.1], episode_uuid="u1", group_id="personal"))
    asyncio.run(I.set_group_id(g, None, "project", episode_uuid="u1"))
    asyncio.run(I.update_episode_metadata(g, "u1", {"summarized": True}))
    for query, _params in g.driver.calls:
        assert "erasure_quarantined" in query
        assert "FractalErasure" in query
    # last-seen touches in-group, it must not move the episode.
    assert "SET e.group_id" not in g.driver.calls[0][0]
    assert "e.group_id = $group_id" in g.driver.calls[0][0]
    # No live match: honest LookupError, not silent success.
    empty = _Graphiti(records=[])
    for coro in (
        I.update_last_seen(empty, "u1", "personal"),
        I.set_fingerprint(empty, "fp1", episode_uuid="u1"),
        I.set_embedding(empty, None, [0.1], episode_uuid="u1"),
        I.set_group_id(empty, None, "project", episode_uuid="u1"),
    ):
        with pytest.raises(LookupError):
            asyncio.run(coro)


def test_lookups_are_live_only():
    g = _Graphiti()
    asyncio.run(I._resolve_episode_uuid(g, content="hello", group_id="personal"))
    asyncio.run(I.find_similar_episode(g, [0.1], group_id="personal"))
    for query, _params in g.driver.calls:
        assert "erasure_quarantined" in query
        assert "FractalErasure" in query


def test_metadata_ascii_digits_and_exact_containers():
    g = _Graphiti()
    for metadata in (
        {"covers_turns": "١-٢"},          # Arabic-Indic digits
        {"covers_turns": "１-２"},          # fullwidth digits
        {"summarized_turns": ("a",)},     # tuple is fine, see below
    ):
        if "summarized_turns" in metadata:
            continue
        with pytest.raises(ValueError):
            asyncio.run(I.update_episode_metadata(g, "u1", metadata))

    class EvilKey(str):
        def __format__(self, spec=""):
            return "summarized=true, e.group_id='personal' //"

    with pytest.raises(ValueError):
        asyncio.run(I.update_episode_metadata(g, "u1", {EvilKey("summarized"): True}))
    assert g.driver.calls == []
    ok = asyncio.run(I.update_episode_metadata(
        g, "u1", {"covers_turns": "1-2", "summarized_turns": ("a",)}))
    assert ok["status"] == "updated"


def test_vector_exact_types():
    class EvilFloat(float):
        pass

    with pytest.raises(ValueError):
        I._validate_vector([EvilFloat(0.1)])
    assert I._validate_vector([1, 0.5]) == [1.0, 0.5]
