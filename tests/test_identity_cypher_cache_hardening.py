"""Identity link Cypher: built once per variant, reused verbatim.

The skeleton chain is ~1,021 replace() calls per expression, six
expressions per query; rebuilding minted a fresh 118,545-char query
and burned ~7 ms on every ensure (probed 2026-12-17, fake driver:
7.83 ms/ensure before, 0.30 ms after). Only two variants exist —
literal 'personal' vs $group_id param — so both are cached and the
cached text must stay byte-identical to a fresh build.
"""
import asyncio

from core import identity


def test_cached_cypher_byte_identical_to_fresh_build():
    for variant in (False, True):
        assert identity._link_cypher(variant) == \
            identity._build_link_cypher(variant)


def test_cache_returns_same_object():
    assert identity._link_cypher(False) is identity._link_cypher(False)
    assert identity._link_cypher(True) is identity._link_cypher(True)
    assert identity._link_cypher(False) is not identity._link_cypher(True)


def test_variants_carry_the_right_group_form():
    literal = identity._link_cypher(True)
    param = identity._link_cypher(False)
    assert "group_id: 'personal'" in literal
    assert "$group_id" not in literal
    assert "group_id: $group_id" in param
    # Conflict counts still precede the write in both variants.
    for cypher in (literal, param):
        assert cypher.index("count(DISTINCT other)") < \
            cypher.index("FOREACH") < cypher.index("MERGE (u:User")


def test_non_bool_key_cannot_poison_cache():
    # Strict `is True` key: truthy non-bools land on the param
    # variant, never mint a third cache entry.
    assert identity._link_cypher(1) is identity._link_cypher(False)
    assert identity._link_cypher("personal") is identity._link_cypher(False)
    assert set(identity._LINK_CYPHER_CACHE) <= {False, True}


def test_ensure_builds_skeleton_once(monkeypatch):
    builds = {"n": 0}
    orig = identity._cypher_skeleton_expr

    def counting(expr):
        builds["n"] += 1
        return orig(expr)

    monkeypatch.setattr(identity, "_cypher_skeleton_expr", counting)
    identity._LINK_CYPHER_CACHE.clear()

    class _Res:
        records = [{"other_users": 0, "other_persons": 0, "uuid": "u-1"}]

    class _Driver:
        def __init__(self):
            self.calls = []

        async def execute_query(self, cypher, **params):
            self.calls.append((cypher, params))
            return _Res()

    driver = _Driver()

    class _G:
        pass

    graphiti = _G()
    graphiti.driver = driver

    class _Client:
        async def ensure_ready(self):
            return graphiti

    monkeypatch.setattr(identity, "get_graphiti_client", lambda: _Client())
    for _ in range(5):
        out = asyncio.run(identity.ensure_user_identity_entity(
            "velan", "Велан", group_id="team"))
        assert out["linked"] is True
    assert builds["n"] == 6  # one build, then cache hits
    assert len({c for c, _ in driver.calls}) == 1
    assert all(p["group_id"] == "team" for _, p in driver.calls)
