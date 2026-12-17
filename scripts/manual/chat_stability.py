#!/usr/bin/env python3
"""Manual /chat stability probe against a running Fractal Memory API.

Bounded by construction (counts are capped, one pooled client, a
semaphore on concurrency), authenticated, owner from instance config.
Results carry status/duration/reply-length only -- never reply text or
error bodies, which are memory surface. Nothing is written to disk
unless --output is given. /chat persists, so --allow-real-memory is
required before any request.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _api_client import (  # noqa: E402
    safe_stderr_print,
    safe_type_name,
    auth_headers, bounded_int, inert, owner_id, reply_len,
    require_real_memory_ack, validated_base,
)

PROMPTS = ("Привет", "Расскажи о себе", "Что ты умеешь?",
           "Как работает память?", "Что такое Graphiti?")


async def one(client, owner: str, marker: str, index: int) -> dict:
    started = time.perf_counter()
    try:
        resp = await client.post("/chat", json={
            "message": f"[{marker}] {PROMPTS[index % len(PROMPTS)]}",
            "user_id": owner})
        payload = resp.json() if resp.status_code == 200 else {}
        timing = payload.get("timing") if isinstance(payload, dict) else None
        timing = timing if isinstance(timing, dict) else {}
        return {"index": index, "status": resp.status_code,
                "ok": resp.status_code == 200,
                "ms": round((time.perf_counter() - started) * 1000, 1),
                "reply_chars": reply_len(payload),
                "degraded": timing.get("degraded_mode") is True,
                "fallback": timing.get("fallback_mode") is True}
    except Exception as exc:  # noqa: BLE001 - type only, no URL/token leak
        return {"index": index, "status": None, "ok": False,
                "ms": round((time.perf_counter() - started) * 1000, 1),
                "reply_chars": 0, "degraded": False, "fallback": False,
                "error_type": safe_type_name(exc)}


def summarise(label: str, rows: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    durations = sorted(r["ms"] for r in rows)
    p95 = durations[min(len(durations) - 1, int(len(durations) * 0.95))] \
        if durations else None
    summary = {"label": label, "total": len(rows), "ok": len(ok),
               "avg_ms": round(statistics.fmean(durations), 1) if durations else None,
               "p95_ms": p95,
               "degraded": sum(r["degraded"] for r in rows),
               "fallback": sum(r["fallback"] for r in rows)}
    print(f"📈 {label}: {summary['ok']}/{summary['total']} ok, "
          f"avg {summary['avg_ms']}ms, p95 {p95}ms, "
          f"degraded {summary['degraded']}, fallback {summary['fallback']}")
    return summary


async def run(sequential: int, parallel: int, concurrent: int) -> tuple[int, dict]:
    import httpx

    marker = f"manual-stability-{uuid4().hex[:12]}"
    owner = owner_id()
    async with httpx.AsyncClient(
            base_url=validated_base(), headers=auth_headers(),
            timeout=60.0) as client:
        health = await client.get("/health")
        print(f"🏥 health status={health.status_code} "
              f"marker={inert(marker)} owner={inert(owner)}")

        seq_rows = [await one(client, owner, marker, i)
                    for i in range(sequential)]

        semaphore = asyncio.Semaphore(concurrent)

        async def guarded(i: int) -> dict:
            async with semaphore:
                return await one(client, owner, marker, i)

        par_rows = list(await asyncio.gather(
            *(guarded(i) for i in range(parallel))))

    report = {"marker": marker,
              "sequential": summarise("sequential", seq_rows),
              "parallel": summarise("parallel", par_rows),
              "rows": seq_rows + par_rows}
    failed = sum(not r["ok"] for r in seq_rows + par_rows)
    print(f"🎯 {'🟢 stable' if not failed else '🔴 failures'}: "
          f"{len(seq_rows) + len(par_rows) - failed}/"
          f"{len(seq_rows) + len(par_rows)} ok")
    return (1 if failed else 0), report


def _write_report(path: Path, report: dict) -> None:
    """Write the report without following a symlink at --output.

    write_text() followed a planted link and overwrote its target;
    O_NOFOLLOW makes the final component refuse instead (the parent
    directory is the operator's own choice)."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-real-memory", action="store_true",
                        help="acknowledge writes into the owner's real memory")
    parser.add_argument("--sequential", default=10,
                        type=lambda v: bounded_int(v, lo=1, hi=50, name="sequential"))
    parser.add_argument("--parallel", default=15,
                        type=lambda v: bounded_int(v, lo=1, hi=50, name="parallel"))
    parser.add_argument("--concurrent", default=5,
                        type=lambda v: bounded_int(v, lo=1, hi=10, name="concurrent"))
    parser.add_argument("--output", type=Path, default=None,
                        help="optional JSON report path (no reply text inside)")
    args = parser.parse_args()
    require_real_memory_ack(args.allow_real_memory, "chat_stability")
    if args.output is not None and args.output.is_symlink():
        # Refuse before any request: the run writes to real memory,
        # so discovering an unwritable report afterwards is too late.
        safe_stderr_print("❌ --output is a symlink; refusing to follow it")
        return 2
    try:
        code, report = asyncio.run(
            run(args.sequential, args.parallel, args.concurrent))
    except Exception as exc:  # noqa: BLE001
        safe_stderr_print(f"❌ {safe_type_name(exc)}")
        return 1
    if args.output is not None:
        try:
            _write_report(args.output, report)
        except OSError as exc:
            safe_stderr_print(f"❌ report not written: {safe_type_name(exc)}")
            return 1
        print(f"📄 report: {inert(str(args.output))}")
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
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
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
