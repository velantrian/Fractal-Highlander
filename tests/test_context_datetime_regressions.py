from datetime import datetime, timedelta, timezone

import pytest

from core.context_guard import recall_guard_fields
from core.datetime_utils import dt_to_iso, normalize_dt
from core.types import ContextReceipt


@pytest.mark.parametrize(
    "value",
    [
        datetime.min.replace(tzinfo=timezone(timedelta(hours=1))),
        datetime.max.replace(tzinfo=timezone(timedelta(hours=-1))),
    ],
)
def test_datetime_outside_representable_utc_range_abstains(value):
    assert normalize_dt(value) is None
    assert dt_to_iso(value) is None


@pytest.mark.parametrize("malformed", [float("inf"), True])
def test_non_count_does_not_become_a_positive_recall_receipt(malformed):
    # Adapted from Codex: our ContextReceipt is stricter and rejects a
    # non-count (and a non-sha256 digest) at construction; either way it
    # must never become a positive recall receipt.
    with pytest.raises(ValueError):
        ContextReceipt(
            status="OK", token_estimate=5, source_counts={"episodes": malformed},
            context_sha256="digest",
        )
    receipt = ContextReceipt(
        status="OK", token_estimate=5, source_counts={"episodes": 0},
        context_sha256="0" * 64,
    )
    # Counts are immutable now (2026-12-16): plain assignment refuses,
    # and even dict.__setitem__ tampering breaks the receipt seal, so
    # the guard attests nothing from a mutated receipt.
    with pytest.raises(TypeError):
        receipt.source_counts["episodes"] = malformed
    dict.__setitem__(receipt.source_counts, "episodes", malformed)
    assert not recall_guard_fields(receipt)["recall_derived"]
    honest = ContextReceipt(
        status="OK", token_estimate=5, source_counts={"entities": 1},
        context_sha256="0" * 64,
    )
    assert recall_guard_fields(honest)["recall_derived"]
