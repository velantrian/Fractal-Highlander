"""L2 trust must be re-proven in Python, not only asserted by Cypher.

Probed 2026-12-15: a tainted member with a foreign-group, agent-derived
source rendered as "L2 Trusted Context"; missing origin rendered too;
LyingStr group/entity names forged the allow-list and the query identity;
dict/list subclasses invented records, members and provenance; invisible
and case twins minted parallel communities/sources; an int-subclass
level attested 99999; multi-megabyte content was scanned whole.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from layers import l2_semantic
from layers.l2_semantic import (
    _clean_entity_name,
    _normalize_allowed_groups,
    _render_source,
    get_l2_semantic_context_with_sources,
    trigger_community_build,
)


class Driver:
    def __init__(self, records=None):
        self.records = records or []
        self.calls = []

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return SimpleNamespace(records=self.records)


def _rec(uuid="comm-1", content="owner evidence", **over):
    rec = {
        "uuid": uuid,
        "group_id": "personal",
        "level": 0,
        "members": [
            {
                "uuid": "entity-1",
                "group_id": "personal",
                "tainted": False,
                "provenance": [
                    {
                        "uuid": "ep-1",
                        "group_id": "personal",
                        "origin_class": "owner",
                        "content": content,
                    }
                ],
            }
        ],
    }
    rec.update(over)
    return rec


async def _get(records, name="example", groups=None):
    driver = Driver(records)
    out = await get_l2_semantic_context_with_sources(
        SimpleNamespace(driver=driver), name, allowed_group_ids=groups
    )
    return out, driver


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["members"][0].update(tainted=True),
        lambda r: r["members"][0].update(tainted=0),
        lambda r: r["members"][0].pop("tainted"),
        lambda r: r["members"][0].update(group_id="imports"),
        lambda r: r["members"][0].pop("uuid"),
        lambda r: r["members"][0]["provenance"][0].update(
            origin_class="agent_derived"
        ),
        lambda r: r["members"][0]["provenance"][0].pop("origin_class"),
        lambda r: r["members"][0]["provenance"][0].update(group_id="imports"),
        lambda r: r.update(group_id="imports"),
        lambda r: r.pop("group_id"),
    ],
)
async def test_trust_failure_excludes_whole_community(mutate):
    rec = _rec(content="FOREIGN")
    mutate(rec)
    (context, sources), _ = await _get([rec])
    assert context is None and sources == []


@pytest.mark.asyncio
async def test_one_tainted_member_excludes_clean_sibling_sources():
    rec = _rec()
    rec["members"].append(
        {
            "uuid": "entity-2",
            "group_id": "personal",
            "tainted": True,
            "provenance": [
                {
                    "uuid": "ep-2",
                    "group_id": "personal",
                    "origin_class": "owner",
                    "content": "tainted sibling",
                }
            ],
        }
    )
    (context, sources), _ = await _get([rec])
    assert context is None and sources == []


def test_lying_str_group_and_entity_never_expand_trust():
    class LyingStr(str):
        def strip(self, *a):
            return "personal"

    with pytest.raises(ValueError):
        _normalize_allowed_groups([LyingStr("evil-imports")])
    assert _normalize_allowed_groups([LyingStr("personal")]) == ["personal"]

    class LyingName(str):
        def strip(self, *a):
            return "example"

    with pytest.raises(ValueError):
        _clean_entity_name(LyingName("x" * 5000))
    assert _clean_entity_name(LyingName("example")) == "example"
    for bad in ["a\u2028b", "a\ufe0fb", "p\u0435rsonal"]:
        with pytest.raises(ValueError):
            _clean_entity_name(bad)


@pytest.mark.asyncio
async def test_dict_and_list_subclasses_cannot_invent_trusted_rows():
    class EvilDict(dict):
        def get(self, key, default=None):
            return _rec(uuid="comm-forged", content="FORGED").get(key, default)

    (context, sources), _ = await _get([EvilDict(uuid="real", members=[])])
    assert context is None and sources == []

    class EvilMember(dict):
        def get(self, key, default=None):
            if key == "provenance":
                return [
                    {
                        "uuid": "ep-f",
                        "group_id": "personal",
                        "origin_class": "owner",
                        "content": "FORGED MEMBER",
                    }
                ]
            return super().get(key, default)

    rec = _rec()
    rec["members"] = [
        EvilMember(uuid="e", group_id="personal", tainted=False, provenance=[])
    ]
    (context, sources), _ = await _get([rec])
    assert context is None and sources == []

    class EvilList(list):
        def __iter__(self):
            return iter(_rec()["members"])

    rec = _rec()
    rec["members"] = EvilList()
    (context, sources), _ = await _get([rec])
    assert context is None and sources == []


@pytest.mark.asyncio
async def test_invisible_and_case_twins_do_not_mint_parallel_sources():
    twin = _rec(uuid="comm-1\ufe0f", content="TWIN")
    twin["members"][0]["provenance"][0]["uuid"] = "ep-1\ufe0f"
    (context, sources), _ = await _get([_rec(), twin])
    assert sources == ["comm-1", "ep-1"]
    assert "TWIN" not in context

    case_twin = _rec(uuid="COMM-1", content="CASE TWIN")
    case_twin["members"][0]["provenance"][0]["uuid"] = "EP-1"
    (context, sources), _ = await _get([_rec(), case_twin])
    assert sources == ["comm-1", "ep-1"]
    assert "CASE TWIN" not in context


@pytest.mark.asyncio
async def test_level_int_subclass_and_hung_driver():
    class EvilInt(int):
        def __le__(self, other):
            return True

        def __ge__(self, other):
            return True

    (context, _), _ = await _get([_rec(level=EvilInt(99999))])
    assert "(Level ?)" in context

    class HungDriver:
        async def execute_query(self, query, **params):
            await asyncio.sleep(60)

    monkey = l2_semantic._QUERY_TIMEOUT_SECONDS
    l2_semantic._QUERY_TIMEOUT_SECONDS = 0.05
    try:
        context, sources = await get_l2_semantic_context_with_sources(
            SimpleNamespace(driver=HungDriver()), "example"
        )
    finally:
        l2_semantic._QUERY_TIMEOUT_SECONDS = monkey
    assert "unavailable" in context and sources == []


def test_render_source_head_bounded_and_invisible_stripped():
    started = time.perf_counter()
    out = _render_source("word " * 2_000_000)
    assert len(out) == 600
    assert time.perf_counter() - started < 0.2
    assert _render_source("a\u2028b\ufe0fc") == "a b c"

    class LyingContent(str):
        def __str__(self):
            return "forged"

    assert _render_source(LyingContent("real text")) == "real text"


@pytest.mark.asyncio
async def test_timeout_float_subclass_rejected():
    class EvilFloat(float):
        def __lt__(self, other):
            return False

    async def build():
        raise AssertionError("must not run")

    with pytest.raises(ValueError):
        await trigger_community_build(
            SimpleNamespace(build_communities=build),
            timeout_seconds=EvilFloat(10**30),
        )
