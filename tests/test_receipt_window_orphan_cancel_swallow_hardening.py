"""Receipt window bound, issue-orphan cleanup, cancellation-swallowing drivers.

2026-12-16 probe: (1) a hand-built receipt issued 2016 / expiring 2126
verified forever — the window was unbounded in Python; (2) issue with an
untrustworthy CREATE answer returned None and left the orphan node;
(3) asyncio.wait_for hung forever on a driver swallowing CancelledError,
and attested a forged success returned after swallowing it.
"""
import asyncio
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from core import read_receipts as rr
from core import recall_telemetry as rt
from core.driver_bounds import bounded_await

TEXT = "shown text"
SRC = {"type": "Episodic", "uuid": "src1", "group_id": None,
       "sha256": hashlib.sha256(TEXT.encode()).hexdigest()}


class _Res:
    def __init__(self, records):
        self.records = records


class _G:
    def __init__(self, driver):
        self.driver = driver


def _stamps(issued_delta_s=-60, window_s=3600):
    now = datetime.now(timezone.utc)
    issued = now + timedelta(seconds=issued_delta_s)
    return issued.isoformat(), (issued + timedelta(seconds=window_s)).isoformat()


class _VerifyDriver:
    def __init__(self, row):
        self.row = row

    async def execute_query(self, cypher, **params):
        if "RETURN r.user_id" in cypher:
            return _Res([self.row])
        if "MATCH (n:Episodic)" in cypher:
            return _Res([{"uuid": "src1", "type": "Episodic", "g": None,
                          "s": TEXT, "c": None, "name": None, "visible": True}])
        return _Res([])


def _verify(row):
    return asyncio.run(rr.verify_read_receipt(
        _G(_VerifyDriver(row)), user_id="velan", receipt_id="r" * 64,
        source_ids=["src1"]))


def _row(**over):
    issued, expires = _stamps()
    row = {"u": "velan", "s": json.dumps([SRC]), "rev": 1, "expired": False,
           "issued_at": issued, "expires_at": expires}
    row.update(over)
    return row


def test_honest_window_verifies():
    assert len(_verify(_row()).sources) == 1


def test_honest_window_as_datetime_objects_verifies():
    issued, expires = _stamps()
    row = _row(issued_at=datetime.fromisoformat(issued),
               expires_at=datetime.fromisoformat(expires))
    assert len(_verify(row).sources) == 1


@pytest.mark.parametrize("over,code", [
    # Issued 2016, expires 2126: DB flag says not expired, window is a lie.
    ({"issued_at": "2016-01-01T00:00:00+00:00",
      "expires_at": "2126-01-01T00:00:00+00:00"}, "receipt_malformed"),
    ({"issued_at": None, "expires_at": None}, "receipt_malformed"),
    ({"issued_at": "hello", "expires_at": "9999-01-01T00:00:00+00:00"},
     "receipt_malformed"),
    # Naive stamps attest nothing.
    ({"issued_at": "2026-12-16T10:00:00",
      "expires_at": "2026-12-16T11:00:00"}, "receipt_malformed"),
    # Window longer than TTL+skew, expiry still in the future.
    (dict(zip(("issued_at", "expires_at"), _stamps(-60, 7200))),
     "receipt_malformed"),
    # Issued in the future beyond skew.
    (dict(zip(("issued_at", "expires_at"), _stamps(3600, 3600))),
     "receipt_malformed"),
    # Expiry already past but the flag lies False.
    (dict(zip(("issued_at", "expires_at"), _stamps(-7200, 3600))),
     "receipt_expired"),
])
def test_bad_window_refused(over, code):
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        _verify(_row(**over))
    assert exc.value.code == code


def test_missing_stamp_keys_refused():
    row = _row()
    del row["issued_at"], row["expires_at"]
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        _verify(row)
    assert exc.value.code == "receipt_malformed"


def test_atomic_fragment_bounds_window():
    assert "fz_rr.issued_at IS NOT NULL" in rr.SOURCES_STILL_HOLD
    assert "duration('PT1H5M')" in rr.SOURCES_STILL_HOLD
    assert "duration('PT5M')" in rr.SOURCES_STILL_HOLD


class _IssueDriver:
    def __init__(self, create_records):
        self.create_records = create_records
        self.queries = []

    async def execute_query(self, cypher, **params):
        self.queries.append((cypher, params))
        if "DELETE" in cypher:
            return _Res([{"n": 1}])
        return _Res(self.create_records)


def _issue(driver):
    return asyncio.run(rr.issue_read_receipt(
        _G(driver), user_id="velan", tool="search",
        items=[{"type": "episode", "uuid": "src1", "group_id": None,
                "raw_text": TEXT}]))


def test_issue_bad_revision_deletes_orphan():
    driver = _IssueDriver([{"revision": "garbage"}])
    assert _issue(driver) is None
    deletes = [(q, p) for q, p in driver.queries if "DELETE" in q]
    assert len(deletes) == 1
    create_params = driver.queries[0][1]
    assert deletes[0][1]["id"] == create_params["id"]
    assert deletes[0][1]["u"] == "velan"


def test_issue_success_no_delete():
    driver = _IssueDriver([{"revision": 3}])
    out = _issue(driver)
    assert out is not None and out["revision"] == 3
    assert not any("DELETE" in q for q, _ in driver.queries)


# --- cancellation-swallowing drivers -------------------------------------

async def _forge_after_swallow():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return "forged"


async def _hang_after_swallow():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        await asyncio.sleep(0.3)
        return "forged-late"


def test_bounded_await_forged_success_not_attested():
    async def main():
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            await bounded_await(_forge_after_swallow(), timeout=0.05)
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_bounded_await_swallowing_hang_is_bounded():
    async def main():
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            await bounded_await(_hang_after_swallow(), timeout=0.05)
        assert time.monotonic() - t0 < 1.0
        await asyncio.sleep(0.4)  # let the abandoned task settle
    asyncio.run(main())


def test_bounded_await_honest_paths():
    async def ok():
        return 42

    async def boom():
        raise ValueError("driver down")

    async def main():
        assert await bounded_await(ok(), timeout=1.0) == 42
        with pytest.raises(ValueError):
            await bounded_await(boom(), timeout=1.0)
        with pytest.raises(ValueError):
            await bounded_await(ok(), timeout=float("inf"))
    asyncio.run(main())


def test_bounded_await_outer_cancellation_propagates():
    async def main():
        task = asyncio.ensure_future(bounded_await(asyncio.sleep(10), timeout=30))
        await asyncio.sleep(0.05)
        task.cancel()
        t0 = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_recall_execute_swallowing_driver_fails_clean(monkeypatch):
    monkeypatch.setattr(rt, "_DRIVER_TIMEOUT_SECONDS", 0.05)

    class ForgeDriver:
        async def execute_query(self, query, **kw):
            return await _forge_after_swallow()

    async def main():
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="unavailable"):
            await rt._execute(ForgeDriver(), "MATCH (n) RETURN n")
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_receipts_rows_swallowing_driver_is_none():
    class ForgeDriver:
        async def execute_query(self, cypher, **params):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return _Res([{"revision": 1}])

    async def main():
        t0 = time.monotonic()
        rows = await rr._rows(_G(ForgeDriver()), "MATCH (r) RETURN r", 1,
                              _timeout=0.05)
        assert rows is None
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())
