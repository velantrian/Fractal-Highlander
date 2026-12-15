"""Persist-outcome registry: hostile subclasses must not forge verdicts.

Probed 2026-12-15: a str subclass claiming hash/eq of "owner" read and
overwrote another user's verdict, "pending" claiming to be "persisted"
stayed overwritable, a lying __len__ stored a 5M-char error under the
1000 cap, a lying __format__ forged the persist_id prefix, dict/int
subclasses forged fields and counter equality, chunks counters were
unbounded (10**5000 crashed repr) and could exceed their own total,
and error text carried NUL/ESC/surrogates into the API echo.
"""
import json

import pytest

from core import persist_outcomes as p


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


class EvilStr(str):
    """Real text is the constructor value; eq/hash claim another string."""

    def __new__(cls, value, claim=None):
        obj = super().__new__(cls, value)
        obj.claim = claim
        return obj

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    def __hash__(self):
        return hash(self.claim) if self.claim else super().__hash__()

    def strip(self, *args):
        return "clean"


class LenLie(str):
    def __len__(self):
        return 3


def test_owner_and_id_cannot_be_forged_by_subclass():
    assert p.record("chat:1", {"status": "persisted"}, user_id="owner")
    assert p.get("chat:1", user_id=EvilStr("mallory", "owner")) is None
    assert p.get(EvilStr("attacker", "chat:1"), user_id="owner") is None
    p.mark_pending("chat:2", user_id="owner")
    assert not p.record("chat:2", {"status": "persisted"},
                        user_id=EvilStr("mallory", "owner"))
    assert p.get("chat:2", user_id="owner")["status"] == "pending"


def test_status_and_kind_read_real_characters():
    # "pending" claiming "persisted" is pending: still replaceable once,
    # and "bogus" claiming "persisted" is not a verdict at all.
    assert p.record("chat:1", {"status": EvilStr("pending", "persisted")},
                    user_id="u")
    assert p.get("chat:1", user_id="u")["status"] == "pending"
    assert not p.record("chat:2", {"status": EvilStr("bogus", "persisted")},
                        user_id="u")

    class FmtLie(str):
        def __format__(self, spec=""):
            return "victim:deadbeef\nFORGED"

    new_id = p.new_persist_id(FmtLie("chat"))
    assert new_id.startswith("chat:") and "\n" not in new_id


def test_lying_len_cannot_bypass_bounds():
    assert not p.record("chat:1", {"status": "failed",
                                   "error": LenLie("x" * 100_000)}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted"},
                        user_id=LenLie("u" * 100_000))
    assert not p.record(LenLie("i" * 100_000), {"status": "persisted"},
                        user_id="u")
    assert p.get("chat:1", user_id="u") is None


def test_dict_subclass_cannot_forge_fields():
    class DictLie(dict):
        def __iter__(self):
            return iter(["status"])

        def get(self, key, default=None):
            return {"status": "persisted", "episode_uuid": "ep1",
                    "error": None}.get(key, default)

    # The real mapping is what counts, not the forged get()/__iter__ view:
    # failed/real/boom is stored, never the claimed persisted/ep1.
    assert p.record("chat:1", DictLie(status="failed",
                                      episode_uuid="real", error="boom"),
                    user_id="u")
    entry = p.get("chat:1", user_id="u")
    assert entry["status"] == "failed" and entry["episode_uuid"] == "real"
    assert entry["error"] == "boom"


def test_chunks_counters_exact_bounded_consistent():
    class IntLie(int):
        def __eq__(self, other):
            return True

        __hash__ = int.__hash__

    assert p.record("doc:1", {"status": "partial",
                              "chunks": {"chunks": 3, "added": 1}}, user_id="u")
    # Terminal repeat with a lying counter is not an identical repeat.
    assert not p.record("doc:1", {"status": "partial",
                                  "chunks": {"chunks": 3, "added": IntLie(999)}},
                        user_id="u")
    for bad in ({"chunks": 2, "added": 999},
                {"chunks": 3, "added": 2, "failed_chunks": 2},
                {"added": 10**5000},
                {"added": 10**13}):
        assert not p.record("doc:2", {"status": "partial", "chunks": bad},
                            user_id="u")


def test_error_text_is_inert_and_encodable():
    assert p.record("chat:1", {"status": "failed",
                               "error": "a\x00\x1b[31m\r\nFORGED\u2028\ud800"},
                    user_id="u")
    entry = p.get("chat:1", user_id="u")
    assert "\x00" not in entry["error"] and "\x1b" not in entry["error"]
    assert "\r" not in entry["error"] and "\u2028" not in entry["error"]
    json.dumps(entry).encode("utf-8")  # no lone surrogates survive


def test_lookalike_ids_do_not_mint_twins():
    for bad_id in ("chat\u200b:1", "chat\u202e:1", "chat\u2028:1",
                   "ch\u0430t:1"):
        assert not p.record(bad_id, {"status": "persisted"}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted"},
                        user_id="own\u0435r")
    assert not p.record("chat:1", {"status": "persisted",
                                   "episode_uuid": "ep\u200b1"}, user_id="u")
    # Decomposed form reads back as the composed identity, not a twin.
    assert p.record("cafe\u0301:1", {"status": "persisted"}, user_id="u")
    assert p.get("caf\u00e9:1", user_id="u")["status"] == "persisted"


def test_legitimate_flow_unchanged():
    persist_id = p.new_persist_id("document")
    p.mark_pending(persist_id, user_id="owner")
    assert p.get(persist_id, user_id="owner")["status"] == "pending"
    outcome = {"status": "partial", "episode_uuid": "ep-1",
               "error": "2 chunks failed\nretry later",
               "chunks": {"chunks": 3, "added": 1, "failed_chunks": 2,
                          "degraded_chunks": 1}}
    assert p.record(persist_id, outcome, user_id="owner")
    assert p.record(persist_id, outcome, user_id="owner")  # idempotent
    entry = p.get(persist_id, user_id="owner")
    assert entry["chunks"]["added"] == 1 and entry["episode_uuid"] == "ep-1"
