"""Shared safety helpers for operator diagnostic/manual scripts.

Diagnostics read the owner's memory graph, so their output is a memory
surface too: erased/quarantined objects must stay invisible (callers add
``core.erasure_guard.visible_node`` to Cypher), stored text must not forge
report lines (inert single-line rendering), output must be bounded, and a
driver must never be created at import time or with a default password.
"""
from __future__ import annotations

import itertools
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Cc/Cf/Cs: newlines, bidi overrides, zero-width marks, lone surrogates.
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f"
                     r"\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff\ud800-\udfff]")


def _real_isinstance(value, types) -> bool:
    # isinstance consults __class__: a hostile property raised
    # RuntimeError/KeyboardInterrupt/SystemExit (secret in message)
    # out of inert/bounded, and a spoofed __class__=str/dict/list
    # crashed the unbound base reads with raw TypeError. Classify by
    # real type only; honest subclasses still pass and are read
    # through the base class, spoofs attest nothing.
    return issubclass(type(value), types)


def _class_claim_is_real(value) -> bool:
    # Generic-stream arm guard (mirror core/provenance): an object
    # claiming a foreign __class__ while inventing rows via __iter__
    # must not attest forged diagnostic records. Honest iterables
    # (claim == real type) are unchanged.
    try:
        return value.__class__ is type(value)
    except BaseException:  # noqa: BLE001 - raising claim attests nothing
        return False


def _cap(value, field: str, ceiling: int) -> int:
    # Exact plain int: an int subclass overriding __le__/__ge__ attested
    # 10**9 as within the ceiling, defeating every bounded scan below
    # (endless driver iterator + evil cap = hang / memory blow-up).
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError(f"{field} must be an int within 1..{ceiling}")
    return value


# Blank glyphs with no visible identity (braille blank, Hangul fillers,
# Khmer inherent, combining grapheme joiner, object replacement): a
# diagnostic line made of them renders as empty yet is a distinct
# stored identity.
_BLANK = frozenset("\u2800\u303f\u3164\u115f\u1160\u17b4\u17b5\u034f\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mc viramas / musical stems render as nothing after a base letter,
# unlike visible Mc vowel signs: "personal"+U+A9C0 minted a twin
# report line and a twin env credential beside the honest spelling.
from core.text_utils import (  # noqa: F401  (safe_stderr_print re-exported)
    MC_VIRAMA_GLYPHS, safe_stderr_print, safe_type_name)

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(char: str) -> bool:
    # All Cf, not only the _UNSAFE ranges: tag characters
    # (U+E0000..U+E007F) and interlinear annotation (U+FFF9..U+FFFB)
    # slipped past the regex and minted report twins rendering as the
    # honest label. Me enclosing marks and variation selectors
    # (incl. Mongolian U+180B..U+180D) are likewise invisible identity.
    if char in _BLANK or char in _MC_VIRAMAS or char in _FORMAT_MN:
        return True
    code = ord(char)
    if (0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF
            or 0x180B <= code <= 0x180D):
        return True
    return unicodedata.category(char) in {"Co", "Cn", "Cf", "Me"}


def _plain_str(value: str) -> str:
    # Read stored characters through the base class: a str subclass
    # overriding __len__/__getitem__ masked a forged line as "SAFE".
    return str.__getitem__(value, slice(None))


def inert(value, *, max_len: int = 200) -> str:
    """One inert line for stored/operator text; never raises on dirty rows."""
    max_len = _cap(max_len, "max_len", 10_000)
    if value is None:
        return "?"
    if _real_isinstance(value, bool):
        return "True" if value else "False"
    if _real_isinstance(value, int):
        # Base-class rendering: an int subclass __str__ forged log lines;
        # a huge int must not be digit-expanded whole either.
        if int.bit_length(value) > 4096:
            return "?"
        return int.__str__(value)
    if _real_isinstance(value, float):
        if not math.isfinite(float.__float__(value)):
            return "?"
        return float.__str__(value)
    if not _real_isinstance(value, str):
        value = safe_type_name(value)
    else:
        value = _plain_str(value)
    # Cap before regex/split: a huge stored string must not be scanned
    # whole just to render its first line.
    truncated = len(value) > 10_000
    raw = value[:10_000]
    # Invisible glyphs are twins in a report line: blank them so the
    # rendered line differs visibly from the honest label.
    raw = "".join(" " if _is_invisible(char) else char for char in raw)
    # NFC: an NFD spelling must render (and dedupe as a bounded() key)
    # as the same line as its NFC twin, not a second identity.
    cleaned = unicodedata.normalize(
        "NFC", " ".join(_UNSAFE.sub(" ", raw).split()))
    # Combining/variation-only text renders as nothing: attest "?"
    # unless some visible letter/number/symbol/punctuation base exists
    # (café, Cyrillic, emoji, "!!!" keep their honest rendering).
    if not any(unicodedata.category(char)[0] in "LNPS"
               for char in cleaned):
        return "?"
    if len(cleaned) > max_len or truncated:
        return cleaned[:max_len] + "…"
    return cleaned


def bounded(value, *, max_items: int = 20, depth: int = 0):
    """Recursively cap a record for printing: items, nesting, string size."""
    max_items = _cap(max_items, "max_items", 10_000)
    if type(depth) is not int or depth < 0:
        raise ValueError("depth must be a non-negative int")
    if depth > 4:
        return "…"
    if _real_isinstance(value, dict):
        # islice, not list(...): materialising a huge record to print 20
        # items defeats the cap. Duplicate inert keys are disambiguated
        # instead of silently overwriting an earlier field.
        out = {}
        # Base-class items/len: a dict subclass __len__ lie hid the
        # truncation marker, attesting a capped record as complete.
        for k, v in itertools.islice(dict.items(value), max_items):
            key = inert(k, max_len=80)
            if key in out:
                suffix = 2
                while f"{key}#{suffix}" in out:
                    suffix += 1
                key = f"{key}#{suffix}"
            out[key] = bounded(v, max_items=max_items, depth=depth + 1)
        if dict.__len__(value) > max_items:
            out["…"] = f"+{dict.__len__(value) - max_items} more"
        return out
    if _real_isinstance(value, (list, tuple, set, frozenset)):
        # Base-class iteration/len for the same subclass-lie reason.
        base = next(b for b in (list, tuple, set, frozenset)
                    if _real_isinstance(value, b))
        out = [bounded(v, max_items=max_items, depth=depth + 1)
               for v in itertools.islice(base.__iter__(value), max_items)]
        if base.__len__(value) > max_items:
            out.append(f"+{base.__len__(value) - max_items} more")
        return out
    if _real_isinstance(value, str):
        return inert(value)
    if value is None or type(value) is bool:
        return value
    if _real_isinstance(value, int):
        if int.bit_length(value) > 4096:
            return "?"
        return int.__int__(value)
    if _real_isinstance(value, float):
        plain = float.__float__(value)
        return plain if math.isfinite(plain) else "?"
    return inert(value)


def print_records(records, *, max_rows: int = 100) -> None:
    max_rows = _cap(max_rows, "max_rows", 10_000)
    if records is None:
        rows = []
    elif _real_isinstance(records, (str, bytes, dict)) or not _class_claim_is_real(records):
        raise TypeError("records must be an iterable of records")
    else:
        # Bounded scan: list(records) on an endless driver iterator hangs.
        try:
            rows = list(itertools.islice(records, max_rows + 1))
        except Exception:
            raise
        except BaseException as exc:  # noqa: BLE001 - driver-raised
            # Mirror bounded_await: a driver KeyboardInterrupt/SystemExit
            # (subclass or exact) must not kill the diagnostic, bypass
            # callers' except Exception, or leak its message in a
            # traceback; partial rows are not attested as a report.
            raise RuntimeError(
                f"record stream raised {safe_type_name(exc)}") from None
    if not rows:
        print("(no records)")
        return
    for rec in rows[:max_rows]:
        try:
            # dict(rec) materialises an endless mapping whole; bounded()
            # already caps dicts, so hand it the record itself.
            data = rec.data() if hasattr(rec, "data") else rec
            rendered = bounded(data)
        except BaseException:  # noqa: BLE001 - dirty row must not kill
            # the report, and a forged interrupt from driver row code
            # must not escape with its message (bounded_await rule).
            print("(unreadable record)")
            continue
        print(rendered)
    if len(rows) > max_rows:
        print(f"… more rows (not printed, showing first {max_rows})")


def clean_env_value(value, *, strip: bool = True):
    """Visible env credential or None.

    An invisible-only value is not set, and an invisible suffix must not
    silently mint a different URI/user/password than the one the operator
    sees in .env (same rule diagnose.py applies to its own env reads;
    core.config already rejects invisible NEO4J_USER, but these scripts
    read env directly and bypassed that layer). Emoji and a combining
    mark after a visible base stay legitimate; a password keeps its
    leading/trailing spaces (strip=False) but no invisible glyphs.
    """
    if type(value) is not str:
        return None
    cleaned = value.strip() if strip else value
    if not cleaned or inert(cleaned) == "?":
        return None
    if any(_is_invisible(char)
           or unicodedata.category(char) in {"Cc", "Cs"}
           # Non-ASCII space separators (Ogham U+1680, NBSP, en quad,
           # ideographic space, Zl/Zp) render as a plain space in
           # inert() yet mint a different URI/user/password than the
           # operator sees; only the ASCII space stays legal.
           or (char != " "
               and unicodedata.category(char) in {"Zs", "Zl", "Zp"})
           for char in cleaned):
        return None
    # Letters/numbers/other-symbols only: a bare "$"/"+" (Sc/Sm)
    # attested a phantom credential nobody can read as an identity.
    if not any(unicodedata.category(char)[0] in "LN"
               or unicodedata.category(char) == "So"
               for char in cleaned):
        return None
    return cleaned


def safe_count(value):
    """Exact non-negative count or None: bool/float/str/negative/huge
    driver values must not attest a graph size (True->1, 1.9->1, -5 and
    10**30 all printed as honest counts before)."""
    if type(value) is int and 0 <= value <= 10 ** 15:
        return value
    return None


def count_text(value) -> str:
    count = safe_count(value)
    return "?" if count is None else str(count)


def bounded_rows(records, cap: int):
    """(rows, truncated): at most ``cap`` rows from a driver result.

    The Cypher LIMIT is the first bound; a forged/hung driver returning
    an endless record stream must not flood the report or hang the
    script, and truncation is said out loud, never silent.
    """
    cap = _cap(cap, "cap", 10_000)
    if records is None or _real_isinstance(records, (str, bytes, dict)) or not _class_claim_is_real(records):
        return [], False
    if _real_isinstance(records, (list, tuple)):
        base = list if _real_isinstance(records, list) else tuple
        rows = list(base.__getitem__(records, slice(cap + 1)))
    else:
        try:
            rows = list(itertools.islice(records, cap + 1))
        except Exception:
            raise
        except BaseException as exc:  # noqa: BLE001 - driver-raised
            # Same bounded_await mirror as print_records: no forged
            # interrupt/exit escape, no secret-bearing traceback, and
            # partial rows are never attested as the audit result.
            raise RuntimeError(
                f"record stream raised {safe_type_name(exc)}") from None
    return rows[:cap], len(rows) > cap


def neo4j_driver_from_env():
    """Sync driver from explicit env only: no default URI/user/password.

    A default password silently targets whatever local graph happens to
    accept it; a missing variable must stop the script before any query.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except BaseException:  # noqa: BLE001 - dotenv is optional; a forged
        # interrupt from env-file parsing must not kill diagnostics.
        pass
    uri = clean_env_value(os.getenv("NEO4J_URI"))
    user = clean_env_value(os.getenv("NEO4J_USER"))
    password = clean_env_value(os.getenv("NEO4J_PASSWORD"), strip=False)
    if not uri or not user or not password:
        raise SystemExit(
            "NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD must be set "
            "(diagnostics never use a default password)")
    from neo4j import GraphDatabase

    # Bounded acquisition: a hung endpoint must not hang diagnostics.
    try:
        return GraphDatabase.driver(
            uri, auth=(user, password), connection_acquisition_timeout=30.0)
    except Exception:
        raise
    except BaseException as exc:  # noqa: BLE001 - driver-raised
        # The message may embed the URI/credentials; attest type only.
        raise RuntimeError(
            f"driver creation raised {safe_type_name(exc)}") from None


QUERY_TIMEOUT_S = 30.0


def read_session(driver):
    """Sync session in server-enforced READ access mode.

    Diagnostics only read the owner's graph; a write clause that ever
    slipped into a diagnostic query must be rejected by Neo4j itself,
    not merely absent by convention (same rule erasure_dry_run applies
    with RoutingControl.READ on the async path).
    """
    from neo4j import READ_ACCESS

    try:
        return driver.session(default_access_mode=READ_ACCESS)
    except Exception:
        raise
    except BaseException as exc:  # noqa: BLE001 - driver-raised
        raise RuntimeError(
            f"session creation raised {safe_type_name(exc)}") from None


def run_read_query(session, cypher: str):
    """Bounded sync query: connection acquisition was already capped in
    neo4j_driver_from_env, but session.run itself had no per-query
    timeout, so one hung statement hung the whole diagnostic."""
    from neo4j import Query

    try:
        return session.run(Query(cypher, timeout=QUERY_TIMEOUT_S))
    except Exception:
        raise
    except BaseException as exc:  # noqa: BLE001 - driver-raised
        # Mirror bounded_await: no forged interrupt/exit escape past
        # callers' except Exception, no secret-bearing traceback.
        raise RuntimeError(
            f"query raised {safe_type_name(exc)}") from None


def owner_id() -> str:
    from core.instance import get_instance_user_id

    return get_instance_user_id()


def record_value(record, key):
    """One field of a driver record, or None; never raises.

    Dict/list/tuple subclasses are read through the base class, so a
    forged __getitem__ cannot attest a label/count the stored row does
    not hold. Other record types (the real neo4j Record) keep their
    subscript API, but a raising subscript attests nothing instead of
    escaping with its message. Classification is by real type:
    isinstance would consult a hostile __class__.
    """
    if _real_isinstance(record, dict):
        return dict.get(record, key)
    if _real_isinstance(record, (list, tuple)):
        base = list if _real_isinstance(record, list) else tuple
        if type(key) is int and -base.__len__(record) <= key < base.__len__(record):
            return base.__getitem__(record, key)
        return None
    try:
        return record[key]
    except BaseException:  # noqa: BLE001 - raising row attests nothing
        return None


def first_label(labels):
    """First label of a real list/tuple via base-class reads, else '?'."""
    if _real_isinstance(labels, (list, tuple)):
        base = list if _real_isinstance(labels, list) else tuple
        if base.__len__(labels):
            return base.__getitem__(labels, 0)
    return "?"


def real_sequence(value):
    """The value if it is a real list/tuple, else [] (no __class__ read)."""
    return value if _real_isinstance(value, (list, tuple)) else []


def safe_attr(obj, name: str):
    """Sync attribute read that attests None instead of escaping.

    No await point, so no genuine cancellation is swallowed: a raising
    property on a driver/client object is simply absent.
    """
    try:
        return getattr(obj, name)
    except BaseException:  # noqa: BLE001 - raising attribute = absent
        return None


def safe_close(driver) -> None:
    """Close a diagnostic driver; a hostile close must not replace the
    report (or the original error) with its own exception."""
    try:
        driver.close()
    except BaseException:  # noqa: BLE001 - cleanup attests nothing
        pass
