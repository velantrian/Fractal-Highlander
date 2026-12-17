"""BackendInfo Mc-virama twins + currency phantoms (2026-12-16 probe).

base.py kept its own invisible table from before the Mc-virama wave:
the nine spacing-mark viramas / musical stems minted invisible twin
backends ("ladybug" + U+A9C0 beside honest "ladybug", both attesting
SMOKE_TESTED), Me enclosing marks twinned likewise, and bare "$"/"€"
(Sc), "+" (Sm), "^" (Sk) attested phantom backend names/roles because
every S category counted as visible base. Notes are prose ("..."/"$"
stay legal there, emoji ZWJ/VS kept) but virama/Me twins in notes are
refused like everywhere else.
"""

from __future__ import annotations

import pytest

from fractal_lab.backends.base import BackendInfo, ValidationStatus

OK = dict(name="ladybug", role="primary graph (lab)", status=ValidationStatus.SMOKE_TESTED)

_MC_VIRAMAS = "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6\U0001193d\U0001d165\U0001d16d"


@pytest.mark.parametrize("virama", list(_MC_VIRAMAS))
@pytest.mark.parametrize("field,base", [("name", "ladybug"), ("role", "graph"), ("notes", "ok")])
def test_mc_virama_twin_refused(field, base, virama):
    with pytest.raises(ValueError):
        BackendInfo(**{**OK, field: base + virama})


@pytest.mark.parametrize("field,base", [("name", "ladybug"), ("role", "graph"), ("notes", "ok")])
def test_me_enclosing_twin_refused(field, base):
    with pytest.raises(ValueError):
        BackendInfo(**{**OK, field: base + "\u20dd"})


@pytest.mark.parametrize("field", ["name", "role"])
@pytest.mark.parametrize("phantom", ["$", "€", "£", "+", "^", "...", "---", "\u093e"])
def test_currency_punctuation_phantom_refused(field, phantom):
    with pytest.raises(ValueError):
        BackendInfo(**{**OK, field: phantom})


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", "ladybug"),
        ("name", "Велан"),
        ("name", "café"),
        ("name", "$100"),
        ("name", "☀"),
        ("name", "का"),  # visible Mc vowel sign stays legal
        ("name", "42"),
        ("role", "primary graph (lab)"),
        ("notes", "family 👨‍👩‍👧 heart ❤️ ok"),
        ("notes", "..."),  # prose punctuation stays legal in notes
        ("notes", ""),
    ],
)
def test_honest_backend_info_kept(field, value):
    # Honest-name legality is the point here; SMOKE_TESTED itself is an
    # evidence claim only canonical ladybug/sqlite may mint (promotion
    # hardening), so non-canonical names attest the weaker status.
    overrides = {field: value}
    if field == "name" and value != "ladybug":
        overrides["status"] = ValidationStatus.NOT_CLAIMED
    info = BackendInfo(**{**OK, **overrides})
    assert getattr(info, field) == value
