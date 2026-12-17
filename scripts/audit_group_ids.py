#!/usr/bin/env python3
"""Read-only audit of group_id coverage and distributions.

Runs the fixed queries in scripts/audit_group_ids.cypher (aggregate counts
only, no memory content) and prints a bounded, inert report.

The Graphiti driver wrapper has no READ-routing knob, so read-only is
enforced here before any connection: every statement must be an
allowlisted read shape (MATCH / OPTIONAL MATCH / CALL { ... } subquery /
SHOW INDEXES) with no write/admin clause, no memory-content property and
a literal LIMIT within the report cap. A tampered .cypher file must not
turn this audit into a writer or a content dump.

Usage:
  docker compose exec -T app python scripts/audit_group_ids.py
"""
from __future__ import annotations

import asyncio
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, print_records, safe_attr  # noqa: E402
from core.driver_bounds import bounded_await  # noqa: E402
from core.migrations import _split_cypher  # noqa: E402

MAX_CYPHER_BYTES = 1_000_000
MAX_STATEMENTS = 100
MAX_LIMIT = 100
_TIMEOUT_S = 30.0

# Write/admin clauses and procedure namespaces, matched as whole words
# outside string/backtick literals on NFKC-folded text, so a fullwidth
# spelling cannot hide a keyword from the scan while the operator sees
# an innocent file. CALL is handled separately: only the CALL { ... }
# subquery form is a read; CALL proc(...) can write (apoc.*, db.*).
_FORBIDDEN = frozenset({
    "CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP",
    "FOREACH", "LOAD", "GRANT", "REVOKE", "DENY", "ALTER", "TERMINATE",
    "KILL", "START", "COMMIT", "ROLLBACK", "PROFILE", "EXPLAIN",
    "APOC", "PERIODIC",
})
# Aggregate audit only: memory-content properties never belong in the
# report, even grouped beside a count.
_CONTENT_PROPS = frozenset({
    "content", "fact", "summary", "name", "uuid", "episode_body",
    "source_description_body", "embedding", "name_embedding",
})
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LIMIT = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)


def _outside_literals(stmt: str) -> str:
    """Statement with '...', \"...\" and `...` spans blanked.

    Keywords inside a literal are data ('DELETE' as a name is an honest
    filter), and a backticked `DELETE` label is an identifier, not a
    clause; only syntax outside literals can write.
    """
    out: list[str] = []
    i, n = 0, len(stmt)
    while i < n:
        ch = stmt[i]
        if ch in ("'", '"', "`"):
            i += 1
            while i < n:
                if stmt[i] == "\\" and ch != "`":
                    i += 2
                    continue
                if stmt[i] == ch:
                    if ch == "`" and i + 1 < n and stmt[i + 1] == "`":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name, safe_stderr_print

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

def _validate_read_only(stmt: str) -> None:
    # Invisible glyphs make the checked text differ from the seen text;
    # refuse rather than guess how the server tokenises them.
    if any((unicodedata.category(ch) in {"Cf", "Co", "Cn", "Cc", "Cs", "Me"}
            and ch not in "\n\r\t")
           or ch in "\u2800\u303f\u3164\u115f\u1160\ufffc\U00013441\U00013442\U0001d159"
           or ch in _FORMAT_MN
           or ch in _MC_VIRAMAS
           or "\ufe00" <= ch <= "\ufe0f"
           or "\U000e0100" <= ch <= "\U000e01ef" for ch in stmt):
        raise ValueError("audit statement contains invisible glyphs")
    syntax = unicodedata.normalize("NFKC", _outside_literals(stmt))
    words = [w.upper() for w in _WORD.findall(syntax)]
    if not words:
        raise ValueError("empty audit statement")
    head = words[:2]
    if head[0] == "SHOW":
        if head != ["SHOW", "INDEXES"]:
            raise ValueError("only SHOW INDEXES is allowed in the audit")
    elif head[0] == "CALL":
        if not re.match(r"\s*CALL\s*\{", syntax, re.IGNORECASE):
            raise ValueError("only CALL { ... } subqueries are allowed")
    elif head[0] not in ("MATCH", "OPTIONAL"):
        raise ValueError(f"audit statement must start with MATCH, "
                         f"OPTIONAL MATCH, CALL {{ or SHOW INDEXES, "
                         f"not {head[0]}")
    bad = _FORBIDDEN.intersection(words)
    if bad:
        raise ValueError(f"write/admin clause in audit statement: "
                         f"{sorted(bad)[0]}")
    if re.search(r"\bCALL\s+(?!\{)", syntax, re.IGNORECASE):
        raise ValueError("procedure CALL is not allowed in the audit")
    props = {p.lower() for p in
             re.findall(r"\.\s*([A-Za-z_][A-Za-z0-9_]*)", syntax)}
    # Bracket/backtick property access hides the name inside a literal
    # the blanking above removed: n['content'] and n.`content` are the
    # same content dump as n.content (2026-12-17 probe). Scan the
    # unblanked NFKC text for those two shapes only, so an honest
    # filter value ('DELETE' as data) stays legal.
    raw = unicodedata.normalize("NFKC", stmt)
    props |= {p.lower() for p in re.findall(
        r"\.\s*`([A-Za-z_][A-Za-z0-9_]*)`", raw)}
    props |= {p.lower() for p in re.findall(
        r"[A-Za-z0-9_\)\]]\s*\[\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*\]",
        raw)}
    leaked = _CONTENT_PROPS.intersection(props)
    if leaked:
        raise ValueError(f"memory-content property in aggregate audit: "
                         f"{sorted(leaked)[0]}")
    if head[0] != "SHOW":
        # Aggregate counts only: a bare node/map projection returns the
        # whole memory object beside any count, and properties() dumps
        # every field; neither belongs in this report.
        if not re.search(r"\b(count|sum)\s*\(", syntax, re.IGNORECASE):
            raise ValueError("audit statement must aggregate (count/sum)")
        if re.search(r"\bproperties\s*\(|\.\*", syntax, re.IGNORECASE):
            raise ValueError("whole-object projection in aggregate audit")
        # A pattern-bound variable returned bare is the whole node/edge;
        # scalar aliases from a subquery (kind, missing) stay honest.
        bound = set(re.findall(r"\(\s*([A-Za-z_]\w*)\s*(?::|\))", syntax))
        bound |= set(re.findall(r"\[\s*([A-Za-z_]\w*)\s*(?::|\])", syntax))
        # A bound variable anywhere in a projection except as a
        # property receiver (n.group_id, n['group_id']) or inside
        # count(...) is the whole node/edge leaving beside the count:
        # collect(n), [n], {node: n}, CASE ... THEN n, keys(n) all
        # passed the old bare-item check (2026-12-17 probe). WITH is a
        # projection too, so WITH n AS x cannot launder the object.
        for clause in re.findall(
                r"\b(?:RETURN|WITH)\s+(?:DISTINCT\s+)?(.+?)"
                r"(?=\bORDER\b|\bLIMIT\b|\bUNION\b|\bWHERE\b|$)",
                syntax, re.IGNORECASE | re.DOTALL):
            for var in bound:
                for m in re.finditer(rf"\b{re.escape(var)}\b", clause):
                    before = clause[:m.start()].rstrip()
                    after = clause[m.end():].lstrip()
                    if after.startswith("."):
                        continue
                    if re.match(r"\[\s*\]", after):
                        continue  # n[ <blanked literal> ] receiver only;
                        # n[$k] dynamic access could name content
                    if re.search(r"\bcount\s*\(\s*(?:DISTINCT\s*)?$",
                                 before, re.IGNORECASE):
                        continue
                    raise ValueError(
                        "whole graph variable in aggregate audit "
                        "projection")
    limits = _LIMIT.findall(syntax)
    if not limits or any(not 1 <= int(v) <= MAX_LIMIT for v in limits):
        raise ValueError(f"audit statement needs a literal LIMIT "
                         f"within 1..{MAX_LIMIT}")


def _load_statements(path: Path) -> list[str]:
    raw_bytes = path.read_bytes()
    if len(raw_bytes) > MAX_CYPHER_BYTES:
        raise ValueError(f"audit cypher file exceeds {MAX_CYPHER_BYTES} bytes")
    statements = _split_cypher(raw_bytes.decode("utf-8-sig"))
    if len(statements) > MAX_STATEMENTS:
        raise ValueError(f"audit cypher file exceeds {MAX_STATEMENTS} statements")
    for stmt in statements:
        _validate_read_only(stmt)
    return statements


async def main() -> None:
    from core.graphiti_client import get_graphiti_client

    statements = _load_statements(
        Path(__file__).resolve().parent / "audit_group_ids.cypher")
    try:
        pending = get_graphiti_client().ensure_ready()
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph client could not be started") from None
    graphiti = await bounded_await(pending, _TIMEOUT_S)
    driver = safe_attr(graphiti, "driver")
    if driver is None:
        raise RuntimeError("graph driver is not available")
    for i, stmt in enumerate(statements, start=1):
        head = inert(stmt.splitlines()[0] if stmt.splitlines() else "", max_len=90)
        print(f"\n=== [{i}/{len(statements)}] {head} ===")
        # bounded_await, not wait_for (2026-12-16 probe): forged/late
        # audit rows must not be attested; abandoned call discarded.
        try:
            pending = driver.execute_query(stmt)
        except BaseException:  # noqa: BLE001 - sync raise before bounded_await
            raise RuntimeError("graph query could not be started") from None
        res = await bounded_await(pending, _TIMEOUT_S)
        # safe_attr + print_records(None): no getattr property raise and
        # no `or []` __bool__ on a forged records list.
        print_records(safe_attr(res, "records"))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # main.py mirror: genuine Ctrl-C and a forged interrupt with a
        # secret-bearing message both end here, message never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        # Exception plus any custom BaseException subclass a forged
        # driver/record raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
