"""Gate fast-path for redact_credential_text (2026-12-17).

Honest 50k-char text cost ~390 ms: the keyword patterns' lazy
[\\w-]*? prefix tries ~80 alternatives at every word.  Each pattern
now carries a gate -- "core" (a literal credential core must be
present in the fold), a required literal/tuple, or None (always
run).  Semantics must be identical to the ungated editor; the
differential fuzz lives in the cycle probe, these tests pin the
gate contract and representative spellings per gate class.
"""
import time

import pytest

from core import text_utils as tu
from core.text_utils import redact_credential_text as redact


def test_gate_shape():
    assert len(tu._CREDENTIAL_PATTERNS) == 21
    for pattern, suffix, gate in tu._CREDENTIAL_PATTERNS:
        assert isinstance(suffix, str)
        assert gate is None or gate == "core" or isinstance(
            gate, (str, tuple))


@pytest.mark.parametrize("text,secret", [
    # core-gated classes
    ("password=hunter2", "hunter2"),
    ("token: abc123", "abc123"),
    ("пароль: секрет123", "секрет123"),
    ("код 123456", "123456"),
    ("ключ доступа xyz789", "xyz789"),
    ("secret answer: my first school", "first school"),
    ("device code 123456", "123456"),
    ("api key ABCD1234", "ABCD1234"),
    ("password alpha123 beta", "alpha123"),
    ("password - alpha123", "alpha123"),
    ("<password>hunter2</password>", "hunter2"),
    ("key: hunter2", "hunter2"),
    ("[password] alpha123", "alpha123"),
    ("password\nalpha123", "alpha123"),
    ("otp 123456", "123456"),
    ("jwt abc.def", "abc.def"),
    # literal-gated classes
    ("https://host/path?sig=abc123&x=1", "abc123"),
    ("https://user:hunter2@host/x", "hunter2"),
    ("-----BEGIN PRIVATE KEY-----\nabc123\n"
     "-----END PRIVATE KEY-----", "abc123"),
    ("sshpass -p hunter2 ssh host", "hunter2"),
    ("curl -u user:hunter2 https://x", "hunter2"),
    ("wget --user=u:hunter2 x", "hunter2"),
    ("mysql -phunter2 db", "hunter2"),
    ("mariadb -phunter2 db", "hunter2"),
    ("card: 4111-1111-1111-1111", "4111"),
    ("iban: DE89370400440532013000", "DE893704"),
    ("Bearer abc123", "abc123"),
    ("basic abc123", "abc123"),
    # always-run provider shapes
    ("sk-proj-abcdefgh12345678", "abcdefgh"),
])
def test_gated_spellings_still_cut(text, secret):
    assert secret not in redact(text)


@pytest.mark.parametrize("text", [
    "honest text about memory and graphs",
    "author: someone", "token_count=5", "monkey: banana",
    "keyboard: qwerty", "error code 404 not found",
    "код ошибки: 404", "compass: north", "password policy: strong",
])
def test_honest_neighbours_stay(text):
    assert redact(text) == text


def test_dotless_i_disables_gating():
    # (?i) pin matches pın; NFKC does not fold ı, so the core
    # "pin" is absent from the fold -- gating must switch off.
    assert "1234" not in redact("pın: 1234")
    assert "DE893704" not in redact("ıban: DE89370400440532013000")


def test_long_honest_text_fast():
    honest = ("The quick brown fox jumps over the lazy dog. "
              "Велан строит партнёра с памятью и опытом. ") * 400
    start = time.perf_counter()
    assert redact(honest) == honest
    # Ungated this was ~390 ms; gated ~27 ms locally.  Bound is
    # generous for loaded CI but far below the ungated cost.
    assert time.perf_counter() - start < 0.2
