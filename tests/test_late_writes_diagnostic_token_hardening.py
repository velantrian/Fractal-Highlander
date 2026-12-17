"""Late-write diagnostics: phantom/twin state and attempted_at attestation.

list_unsettled_writes feeds settlement decisions, yet its state and
attempted_at checks were a bare category list: punctuation-only ("..."),
combining-only, Mc-virama, variation-selector/blank-glyph twins of a real
state ("OPEN"+U+FE0F, "OPEN"+U+3164), padded and empty timestamps all
attested a blocker a reader cannot inspect. Exact visible tokens only;
honest state words and ISO timestamps stay. Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw


class _Driver:
    def __init__(self, seq):
        self.seq = list(seq)

    async def execute_query(self, cypher, **params):
        return NS(records=self.seq.pop(0) if self.seq else [])


def _g(state="OPEN", attempted_at="2026-12-16T00:00:00+00:00"):
    row = {"kind": "ingest", "key": "k1", "group_id": "personal",
           "state": state, "episode_uuid": None,
           "attempted_at": attempted_at, "events": []}
    return NS(driver=_Driver([[row], []]))


@pytest.mark.parametrize("state", [
    "...", "///", "\u0301\u0301", "\ua9c0", "OPEN\ufe0f", "OPEN\u3164",
    "OPEN\u2800", "OPEN ", " OPEN", "", "OPEN\u200b", "ＯＰＥＮ",
])
@pytest.mark.asyncio
async def test_phantom_or_twin_state_refused(state):
    with pytest.raises(ValueError, match="malformed unsettled-write state"):
        await lw.list_unsettled_writes(_g(state=state))


@pytest.mark.parametrize("attempted_at", [
    "...", "\ua9c0", "\u3164", "  ", "", "2026\ufe0f", "2026-12-16 ",
    "2026\u0301", "2026\u200b-12-16",
])
@pytest.mark.asyncio
async def test_phantom_or_twin_attempted_at_refused(attempted_at):
    with pytest.raises(ValueError, match="malformed unsettled-write attempted_at"):
        await lw.list_unsettled_writes(_g(attempted_at=attempted_at))


@pytest.mark.parametrize("state,attempted_at", [
    ("OPEN", "2026-12-16T00:00:00+00:00"),
    ("RECONCILIATION_REQUIRED", "2026-12-16"),
    ("PENDING", "2026-12-16T00:00:00.123456789Z"),
    (None, None),
])
@pytest.mark.asyncio
async def test_honest_diagnostics_kept(state, attempted_at):
    out = await lw.list_unsettled_writes(
        _g(state=state, attempted_at=attempted_at))
    assert out[0]["state"] == state
    assert out[0]["attempted_at"] == attempted_at
