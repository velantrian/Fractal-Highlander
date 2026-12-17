"""Full permission cycle through the ordinary write path (Codex audit).

Owner writes a fact through the normal store (not a hand-built test
record), grants one recipient; after restart the allowed recipient
gets it in the agent packet and a denied one does not (no text, no
id/metadata); owner revokes through the normal path and the next
model packet no longer contains it for the former recipient, while
the owner still sees it.
"""
import json
import sqlite3
import subprocess
import sys

import pytest

from core.agent_v6 import AgentV6, HostToolbox
from core.contracts_v6 import SearchIndexInput
from core.fact_store import FactStore

OWNER = "velan:highlander_dev"
SECRET = "Код сейфа жены — 481516."
OPEN = "Бюджет поездки жены — 900 евро."


def packet_blob(records, requester, question="Какой код сейфа жены и бюджет поездки?"):
    packets = []

    def model(packet):
        packets.append(json.dumps(packet, ensure_ascii=False, default=str))
        return {"tool_calls": [{"name": "submit_verdict", "args": {
            "verdict": "UNKNOWN", "answer": "Не знаю.",
            "claims": [{"claim": "Не найдено.", "provenance": "NOT_FOUND",
                        "evidence_refs": []}]}}]}

    AgentV6(records, model, owner_scope=OWNER,
            requester_id=requester).run(question)
    assert packets
    return "\n".join(packets)


def search_blob(records, requester, query="код сейфа жены бюджет поездки"):
    tb = HostToolbox(records, owner_scope=OWNER, requester_id=requester)
    hits = tb.search_index(SearchIndexInput(query, limit=10)).hits
    return json.dumps([h.__dict__ for h in hits],
                      ensure_ascii=False, default=str)


def test_full_cycle_write_restart_revoke(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    secret_id = store.write_fact(OWNER, SECRET, allowed_recipients=("wife",),
                                 observed_by=(OWNER, "wife"))
    store.write_fact(OWNER, OPEN, allowed_recipients=("wife", "travel_agent"),
                     observed_by=(OWNER, "wife"))
    store.write_fact(OWNER, "Личный дневник владельца.")  # legacy owner-only
    store.close()

    # Restart: a fresh store object on the same file.
    store = FactStore(db)
    records = store.records(OWNER)
    wife = packet_blob(records, "wife")
    assert "481516" in wife and "900" in wife
    agent = packet_blob(records, "travel_agent")
    assert "481516" not in agent and secret_id not in agent
    assert "дневник" not in agent and "900" in agent
    owner = packet_blob(records, None)
    assert "481516" in owner
    assert "дневник" in search_blob(records, None, "личный дневник владельца")

    # Revoke through the normal path; next packet must drop the fact.
    assert store.revoke_recipient(OWNER, secret_id, "wife") is True
    records = store.records(OWNER)
    wife_after = packet_blob(records, "wife")
    assert "481516" not in wife_after and secret_id not in wife_after
    assert "900" in wife_after  # other grant untouched
    assert "481516" in packet_blob(records, None)  # owner still sees
    store.close()

    # Revocation survives another restart.
    store = FactStore(db)
    assert "481516" not in search_blob(store.records(OWNER), "wife")
    assert "481516" in search_blob(store.records(OWNER), None)
    store.close()


def test_restart_in_new_process(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    store.write_fact(OWNER, SECRET, allowed_recipients=("wife",),
                     observed_by=(OWNER, "wife"))
    store.close()
    code = (
        "import json,sys; sys.path.insert(0,'.');"
        "from core.fact_store import FactStore;"
        "from core.agent_v6 import HostToolbox;"
        "from core.contracts_v6 import SearchIndexInput;"
        f"s=FactStore({str(db)!r}); r=s.records({OWNER!r});"
        "out={};"
        "[out.__setitem__(q,[h.snippet for h in HostToolbox(r,owner_scope="
        f"{OWNER!r},requester_id=q).search_index("
        "SearchIndexInput('код сейфа жены')).hits])"
        " for q in ('wife','travel_agent')];"
        "print(json.dumps(out,ensure_ascii=False))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert any("481516" in s for s in out["wife"])
    assert out["travel_agent"] == []


def test_write_path_validation_and_owner_only_legacy(tmp_path):
    store = FactStore(tmp_path / "facts.db")
    with pytest.raises(ValueError):
        store.write_fact(OWNER, SECRET, allowed_recipients=("wife\u2800",))
    with pytest.raises(ValueError):
        store.write_fact(OWNER, SECRET, allowed_recipients=("wife", "wife"))
    with pytest.raises(ValueError):
        store.write_fact(OWNER, "")
    fid = store.write_fact(OWNER, SECRET)
    with pytest.raises(ValueError):
        store.write_fact(OWNER, OPEN, fact_id=fid)  # duplicate id
    records = store.records(OWNER)
    assert "481516" not in search_blob(records, "wife")  # owner-only
    assert "481516" in search_blob(records, None)
    # Foreign owner cannot revoke or read another owner's facts.
    assert store.revoke_recipient("alice", fid, "wife") is False
    assert store.records("alice") == []
    store.close()


def test_grant_after_write_and_tampered_row_fails_closed(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    fid = store.write_fact(OWNER, SECRET, observed_by=(OWNER,))
    assert "481516" not in search_blob(store.records(OWNER), "wife")
    assert store.grant_recipient(OWNER, fid, "wife") is True
    assert "481516" in search_blob(store.records(OWNER), "wife")
    store.close()
    # Tamper with the stored audience: a forged twin must not open it.
    conn = sqlite3.connect(db)
    conn.execute("UPDATE facts SET allowed_recipients=? WHERE fact_id=?",
                 (json.dumps(["travel_agent\u2800"]), fid))
    conn.commit()
    conn.close()
    store = FactStore(db)
    with pytest.raises(ValueError):
        store.records(OWNER)
    store.close()
