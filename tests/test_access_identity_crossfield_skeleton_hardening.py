"""Cross-field skeleton twins in access_gate + identity (2026-12-16).

Within-list dedupe already existed, but the owner was never compared
with the audience: MemoryFact owner="owner", allowed=("0wner",) was
accepted and recipient_allowed granted the twin; allowed/observed
twins sealed clean; AccessRequest("owner", "0wner") was accepted;
fact_id "0wner" rendered "[0wner]" beside owner "owner". Identity
had no skeleton at all: user="ace"+person="асе", person_name
"ace асе" and user="persona1"+group="personal" all linked, and the
exact-match Cypher minted parallel ace/асе persons and
Personal/personal partitions across calls. Exact matches stay
honest (owner listed as recipient, wife in both lists, user "ace"
for person "Ace"); only a differently-spelled visual twin refuses.
"""
import asyncio
import hashlib
import json
import re

import pytest

from core import identity
from core.access_gate import (AccessRequest, MemoryFact, decide,
                              gate_facts, gate_metadata_intact,
                              gate_metadata_seal, recipient_allowed)

OWNER_TWINS = [("owner", "0wner"), ("l1", "I1"), ("ace", "асе"),
               ("Wife", "wife"), ("B1", "В1"), ("log1", "logl"),
               ("O0", "00"), ("personal", "Personal")]


# ------------------------------------------------------------- access_gate
@pytest.mark.parametrize("owner,twin", OWNER_TWINS)
def test_owner_twin_in_allowed_recipients_refused(owner, twin):
    with pytest.raises(ValueError):
        MemoryFact("f1", owner, "secret text", (twin,), (owner,))
    with pytest.raises(ValueError):
        recipient_allowed(owner, twin, (twin,), (owner,))


@pytest.mark.parametrize("owner,twin", OWNER_TWINS[:3])
def test_owner_twin_in_observed_by_refused(owner, twin):
    with pytest.raises(ValueError):
        MemoryFact("f1", owner, "secret text", ("wife",), (twin,))
    with pytest.raises(ValueError):
        MemoryFact("f1", owner, "secret text", ("wife",), (owner, twin))


@pytest.mark.parametrize("a,b", [("l1", "I1"), ("ace", "асе"),
                                 ("Wife", "wife")])
def test_allowed_vs_observed_twins_refused_and_unsealable(a, b):
    with pytest.raises(ValueError):
        MemoryFact("f1", "owner", "secret text", (a,), ("owner", b))
    with pytest.raises(ValueError):
        gate_metadata_seal((a,), ("owner", b))
    # A seal forged over the raw JSON of a twin audience is not intact.
    raw = json.dumps([[a], ["owner", b]], ensure_ascii=False,
                     separators=(",", ":"))
    forged = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert gate_metadata_intact(forged, (a,), ("owner", b)) is False


@pytest.mark.parametrize("owner,twin", OWNER_TWINS)
def test_access_request_owner_requester_twins_refused(owner, twin):
    with pytest.raises(ValueError):
        AccessRequest(owner, twin)


@pytest.mark.parametrize("owner,twin", OWNER_TWINS[:4])
def test_fact_id_twin_of_owner_refused(owner, twin):
    with pytest.raises(ValueError):
        MemoryFact(twin, owner, "secret text", ("wife",), (owner,))


def test_tampered_and_resealed_crossfield_twin_refused():
    fact = MemoryFact("f1", "owner", "secret text", ("wife",), ("owner",))
    object.__setattr__(fact, "allowed_recipients", ("0wner",))
    object.__setattr__(fact, "_seal", fact._compute_seal())
    with pytest.raises(ValueError):
        decide(fact, AccessRequest("owner", "wife"))

    req = AccessRequest("owner", "wife")
    object.__setattr__(req, "requester_id", "0wner")
    object.__setattr__(req, "_seal", req._compute_seal())
    honest = MemoryFact("f1", "owner", "secret text", ("wife",),
                        ("owner",))
    with pytest.raises(ValueError):
        decide(honest, req)


def test_access_honest_exact_and_distinct_still_work():
    # Owner honestly listed in both audiences; wife in both lists.
    fact = MemoryFact("f1", "owner", "secret text",
                      ("owner", "wife", "husband", "S5", "55"),
                      ("owner", "wife"))
    assert recipient_allowed("owner", "wife", fact.allowed_recipients,
                             fact.observed_by) is True
    assert recipient_allowed("owner", "owner", (), ("owner",)) is True
    assert AccessRequest("owner", "owner").requester_id == "owner"
    # Exact fact_id == owner is not a twin spelling.
    assert MemoryFact("owner", "owner", "secret text", ("wife",),
                      ("owner",)).fact_id == "owner"
    result = gate_facts((fact,), AccessRequest("owner", "husband"))
    assert len(result.allowed) == 1


# ---------------------------------------------------------------- identity
class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return _Res([{"other_users": 0, "other_persons": 0,
                      "uuid": "u-1"}])


def _run(driver, monkeypatch, *args, **kwargs):
    graphiti = type("G", (), {"driver": driver})()

    class _Client:
        async def ensure_ready(self):
            return graphiti

    monkeypatch.setattr(identity, "get_graphiti_client",
                        lambda: _Client())
    return asyncio.run(
        identity.ensure_user_identity_entity(*args, **kwargs))


@pytest.mark.parametrize("user,person,group", [
    ("ace", "асе", "personal"),          # user twin of person
    ("ace", "Bob асе", "personal"),      # user twin of a name word
    ("user-a", "ace асе", "personal"),   # twin words inside the name
    ("user-a", "Ace ace", "personal"),   # case-twin words in the name
    ("persona1", "Велан", "personal"),   # user twin of the partition
    ("Personal", "Велан", "personal"),   # case-twin user/partition
    ("user-a", "persona1", "personal"),  # person twin of the partition
    ("l1", "I1", "personal"),
])
def test_identity_within_call_crossfield_twins_refused(
        monkeypatch, user, person, group):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(driver, monkeypatch, user, person, group_id=group)
    assert driver.calls == []


def test_identity_honest_combinations_still_link(monkeypatch):
    driver = _Driver()
    out = _run(driver, monkeypatch, "velan", "Велан Velan",
               group_id="personal")
    assert out["linked"] is True
    # Pure-case user/name is the honest convention, not a twin.
    assert _run(_Driver(), monkeypatch, "ace", "Ace",
                group_id="personal")["linked"] is True
    assert _run(_Driver(), monkeypatch, "anne", "Anne-Marie",
                group_id="personal")["linked"] is True
    # Exact user == partition spelling is not a twin.
    assert _run(_Driver(), monkeypatch, "personal", "Велан",
                group_id="personal")["linked"] is True


def test_identity_cross_call_twin_scan_gates_the_write(monkeypatch):
    driver = _Driver()
    _run(driver, monkeypatch, "ace", "Велан", group_id="personal")
    cypher, params = driver.calls[0]
    # Driver parameter contract unchanged; skeleton computed in-query
    # on both sides of each twin comparison.
    assert params == {"user_id": "ace", "person_name": "Велан",
                      "group_id": "personal"}
    assert identity._cypher_skeleton_expr("twin_user.user_id") in cypher
    assert identity._cypher_skeleton_expr("$user_id") in cypher
    assert identity._cypher_skeleton_expr("twin_entity.name") in cypher
    assert identity._cypher_skeleton_expr("$person_name") in cypher
    assert identity._cypher_skeleton_expr("$group_id") in cypher
    # Twin user/entity scans run before, and gate, every MERGE.
    assert cypher.index("twin_user") < cypher.index("FOREACH")
    assert cypher.index("twin_entity") < cypher.index("FOREACH")
    assert cypher.index("FOREACH") < cypher.index("MERGE (u:User")
    assert "twin_users = 0" in cypher and "twin_entities = 0" in cypher
    # Twin counts surface as conflicts, never as a silent link.
    assert "other_users + twin_users" in cypher
    assert "other_persons + twin_entities" in cypher


def _simulate_cypher_skeleton(expr: str, value: str) -> str:
    """Apply the generated replace/toLower chain as Neo4j would."""
    # Pair endings appear in application order (innermost first);
    # replaces wrapping toLower apply after it.
    pairs = re.findall(r",\s*'(.)',\s*'(.+?)'\)", expr)
    wrapping = expr[:expr.index("toLower(")].count("replace(")
    out = value
    for src, dst in pairs[:len(pairs) - wrapping]:
        out = out.replace(src, dst)
    out = out.lower()
    for src, dst in pairs[len(pairs) - wrapping:]:
        out = out.replace(src, dst)
    return out


@pytest.mark.parametrize("value", [
    "Велан", "ВЕЛАН", "велан", "B1", "В1", "ace", "асе", "Personal",
    "personal", "persona1", "Wife", "wife", "O0", "00", "l1", "I1",
    "Mira", "owner", "0wner", "log1", "logl", "Ace Smith", "асе",
])
def test_cypher_skeleton_matches_python_registry(value):
    expr = identity._cypher_skeleton_expr("x")
    assert _simulate_cypher_skeleton(expr, value) == \
        identity._identity_key(value)
