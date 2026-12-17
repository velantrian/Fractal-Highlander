"""Log-forging via dynamic type names (Strazh probe 2026-12-16).

type('X\\nFAKE LOG RECORD', (), {})() made normalize_dt emit a two-line
log record whose second line was attacker text; the same applied to
exception type names in the conversion handlers. Central
core.text_utils.safe_type_name attests only identifier-shaped names.
"""
import logging

import pytest

from core.datetime_utils import normalize_dt
from core.text_utils import safe_type_name


@pytest.mark.parametrize("name", [
    "X\nFAKE LOG RECORD admin",
    "X\rFAKE",
    "X\x1b[31mred",
    "X\u202eevil",
    "X\u200bhidden",
    "with space",
    "9leading-digit",
    "x" * 500,
    "",
    "кириллица",
])
def test_dynamic_type_name_collapses(name):
    assert safe_type_name(type(name, (), {})()) == "object"


@pytest.mark.parametrize("value,expected", [
    (42, "int"), ("s", "str"), (None, "NoneType"), ([], "list"),
    (ValueError("x"), "ValueError"),
])
def test_honest_type_names_kept(value, expected):
    assert safe_type_name(value) == expected


def test_normalize_dt_log_is_one_line(caplog):
    evil = type("X\nFAKE LOG RECORD admin", (), {})()
    with caplog.at_level(logging.WARNING, logger="core.datetime_utils"):
        assert normalize_dt(evil) is None
    for record in caplog.records:
        assert "\n" not in record.getMessage()
        assert "FAKE" not in record.getMessage()


def test_to_native_exception_type_name_not_forged(caplog):
    boom = type("Boom\nFAKE2", (Exception,), {})

    class Wrapper:
        def to_native(self):
            raise boom()

    with caplog.at_level(logging.WARNING, logger="core.datetime_utils"):
        assert normalize_dt(Wrapper()) is None
    for record in caplog.records:
        assert "\n" not in record.getMessage()
        assert "FAKE2" not in record.getMessage()
