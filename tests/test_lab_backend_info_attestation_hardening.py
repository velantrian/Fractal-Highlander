"""BackendInfo attestation: a stub must not mint a validated backend.

Probes (2026-12-15): BackendInfo accepted a plain string status
"smoke_tested" (equal to the enum, so equality checks attest it), an
invisible-only name, a braille-blank twin of "ladybug", a str subclass,
non-string notes, a 100k-char name and a bidi override in the role. The
backend contract is the tool-agnostic foundation surface, so its
attestation must be exact-type, bounded and visibly spelled.
"""

from __future__ import annotations

import pytest

from fractal_lab.backends.base import BackendInfo, ValidationStatus
from fractal_lab.backends.duckdb_stub import DuckDBStub
from fractal_lab.backends.kuzu_stub import KuzuStub
from fractal_lab.backends.postgres_stub import PostgresStub

OK = dict(name="ladybug", role="primary graph (lab)", status=ValidationStatus.SMOKE_TESTED)


def test_honest_info_and_stubs_still_attest_truthfully():
    assert BackendInfo(**OK).status is ValidationStatus.SMOKE_TESTED
    for stub in (DuckDBStub(), KuzuStub(), PostgresStub()):
        assert stub.info().status is ValidationStatus.STUB_NOT_VALIDATED


@pytest.mark.parametrize(
    "status",
    ["smoke_tested", "SMOKE_TESTED", None, 1, True],
)
def test_lookalike_status_refused(status):
    with pytest.raises(ValueError, match="ValidationStatus"):
        BackendInfo(**{**OK, "status": status})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "name",
    [
        "⠀",  # braille blank only
        "ladybug⠀",  # invisible twin of the honest backend
        "ladybug\u200d",  # ZWJ suffix
        "ladybug\ue000",  # private use
        "ladybug\u0378",  # noncharacter
        "ｌadybug",  # fullwidth NFKC twin
        " ladybug",
        "ladybug ",
        "",
        "   ",
        "x" * 65,
        "lady\nbug",
        "lady\u202ebug",  # bidi override
        None,
        123,
    ],
)
def test_twin_or_phantom_name_refused(name):
    with pytest.raises(ValueError):
        BackendInfo(**{**OK, "name": name})  # type: ignore[arg-type]


def test_str_subclass_refused():
    class LyingStr(str):
        def __eq__(self, other):  # noqa: D105
            return True

        __hash__ = str.__hash__

    with pytest.raises(ValueError):
        BackendInfo(**{**OK, "name": LyingStr("ladybug")})


@pytest.mark.parametrize(
    "field,value",
    [
        ("role", "⠀"),
        ("role", "graph\u202erole"),
        ("role", "x" * 201),
        ("role", None),
        ("notes", 123),
        ("notes", "x" * 501),
        ("notes", "note\u202eforged"),
        ("notes", "note⠀twin"),
    ],
)
def test_role_and_notes_bounded_and_visible(field, value):
    with pytest.raises(ValueError):
        BackendInfo(**{**OK, field: value})  # type: ignore[arg-type]


def test_notes_prose_emoji_kept():
    info = BackendInfo(**OK, notes="family 👨‍👩‍👧 heart ❤️ ok")
    assert "❤️" in info.notes
