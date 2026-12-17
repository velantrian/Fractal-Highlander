"""Erasure scope/guard: Mc-virama twins + currency phantoms.

Probe before the fix: erasure_guard._clean_id accepted all nine Mc
viramas/musical stems ("personal" + U+A9C0 minted a parallel group the
erasure would attest while the real group stayed untouched) and an Mn
twin ("personal" + U+20D0), while erasure_scope._inert_id refused them
only incidentally via mixed-script detection. Both accepted a bare
"$"/"€" (Sc) as a phantom id. erasure_dry_run already refused all of
these; scope and guard must agree with it and with each other.
"""
import pytest

from core.erasure_guard import _clean_id, candidate_key
from core.erasure_scope import _id_list, _inert_id, _require_id

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_guard_refuses_virama_twin(virama):
    for bad in ("personal" + virama, virama + "personal", "uuid-1" + virama,
                virama):
        with pytest.raises(ValueError):
            _clean_id(bad, "group_id")


@pytest.mark.parametrize("virama", VIRAMAS)
def test_scope_refuses_virama_twin(virama):
    assert _inert_id("personal" + virama) is None
    assert _inert_id("uuid-1" + virama) is None
    with pytest.raises(ValueError):
        _require_id("personal" + virama, "group_id")
    with pytest.raises(ValueError):
        _id_list(["u1", "u2" + virama], "seed entities")


@pytest.mark.parametrize("bad", ["$", "€", "£", "...", "---", "___"])
def test_currency_punctuation_phantom_refused(bad):
    assert _inert_id(bad) is None
    with pytest.raises(ValueError):
        _clean_id(bad, "uuid")


def test_guard_refuses_mn_twin_like_scope():
    assert _inert_id("personal\u20d0") is None
    with pytest.raises(ValueError):
        _clean_id("personal\u20d0", "group_id")


@pytest.mark.parametrize("virama", VIRAMAS)
def test_candidate_key_never_admits_virama_twin(virama):
    honest = {"type": "entity", "uuid": "u1", "group_id": "personal"}
    assert candidate_key(honest) == ("entity", "u1", "personal")
    twin = dict(honest, group_id="personal" + virama)
    assert candidate_key(twin) == ("", "", "")
    assert candidate_key(dict(honest, group_id="$")) == ("", "", "")


@pytest.mark.parametrize("good", ["personal", "Велан", "$100", "☀", "🧠",
                                  "का", "a\u093e", "42", "u1", "a-b_c:1"])
def test_honest_ids_still_pass_both_layers(good):
    assert _inert_id(good) == good
    assert _clean_id(good, "group_id") == good


def test_known_asymmetries_kept():
    # Pre-existing, documented: scope keeps café, guard keeps inner space.
    assert _inert_id("café") == "café"
    assert _clean_id("my group", "group_id") == "my group"
