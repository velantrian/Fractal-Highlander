"""Egyptian-blank / null-notehead twins in the five remaining modules.

Centre text_utils, identity, instance/model_policy, migrations,
dedupe_review, memory_import, erasure_dry_run, graphrag_policy and
persist_outcomes already refuse Egyptian full/half blank
(U+13441/U+13442, Lo) and the musical null notehead (U+1D159, So),
which render as nothing.  Probed 2026-12-16: conversation_buffer,
derived_graph, late_writes, observer and recall_telemetry still kept
local blank sets without them -- "velan"+U+13441 minted a parallel
buffer partition and a parallel telemetry partition, "node"+U+13442 a
twin derived-graph label, "personal"+U+1D159 a late-write group whose
hold check misses the real group (fail-open), "place"+U+13441 a twin
Observer route, a blank alone attested a phantom label/essence
(Lo/So pass the visible-base checks), replayed buffer content kept
the blank splitting a word, and a recall query carrying one split
into a parallel fingerprint.  Visible Egyptian lost sign U+13443 and
the real notehead U+1D158 stay legitimate.
"""
import pytest

from core.conversation_buffer import _clean_id as buffer_id
from core.conversation_buffer import _strip_invisible
from core.derived_graph import _label
from core.late_writes import _diagnostic_token, _require_id
from core.observer import _plain_id, _plain_visible
from core.recall_telemetry import _clean_id as telemetry_id
from core.recall_telemetry import query_fingerprint
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]


@pytest.mark.parametrize("glyph", _BLANKS)
def test_buffer_partition_blank_twin_refused(glyph):
    assert buffer_id("velan" + glyph) is None
    assert buffer_id("ve" + glyph + "lan") is None
    assert buffer_id(glyph) is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_buffer_replay_strips_blank(glyph):
    assert _strip_invisible("hello" + glyph + "world") == "helloworld"


@pytest.mark.parametrize("glyph", _BLANKS)
def test_derived_label_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _label("node" + glyph, "label")
    with pytest.raises(ValueError):
        _label("node" + glyph, "label", identifier=True)
    with pytest.raises(ValueError):
        _label(glyph, "label")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_late_write_group_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _require_id("personal" + glyph, "group_id")
    with pytest.raises(ValueError):
        _require_id(glyph, "group_id")
    with pytest.raises(ValueError):
        _diagnostic_token("OPEN" + glyph, "state")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_observer_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        _plain_id("place" + glyph)
    with pytest.raises(ValueError):
        _plain_visible("essence" + glyph)
    with pytest.raises(ValueError):
        _plain_visible(glyph)


@pytest.mark.parametrize("glyph", _BLANKS)
def test_recall_telemetry_blank_twin_refused(glyph):
    with pytest.raises(ValueError):
        telemetry_id("user" + glyph, "user_id")
    with pytest.raises(ValueError):
        telemetry_id(glyph, "user_id")


@pytest.mark.parametrize("glyph", _BLANKS)
def test_recall_fingerprint_blank_not_parallel(glyph):
    assert query_fingerprint("hello" + glyph + "world") == \
        query_fingerprint("helloworld")
    with pytest.raises(ValueError):
        query_fingerprint(glyph)


def test_honest_labels_still_work():
    assert buffer_id("velan") == "velan"
    assert _label("node", "label") == "node"
    assert _require_id("personal", "group_id") == "personal"
    assert _plain_id("place") == "place"
    assert _plain_visible("essence") == "essence"
    assert telemetry_id("user", "user_id") == "user"
    # Visible neighbours stay legal: lost sign and real notehead.
    assert _label(f"sign{LOST_SIGN}", "label") == f"sign{LOST_SIGN}"
    assert _plain_visible("note\U0001d158") == "note\U0001d158"
