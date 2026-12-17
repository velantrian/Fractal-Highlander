#!/usr/bin/env python3
"""Manual Chat Memory smoke against a running Fractal Memory API.

Every /chat call persists into the owner's real memory, so this needs
--allow-real-memory. Prompts carry a unique synthetic marker (no invented
facts about real people) so the run stays identifiable and erasable.
The verdict counts actual responses: a failed request can no longer be
reported as "✅ Working".
"""
import argparse
import asyncio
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


async def run(turns: int) -> int:
    import httpx

    marker = f"manual-smoke-{uuid4().hex[:12]}"
    owner = owner_id()
    results: list[tuple[str, bool, int]] = []

    async def chat(client, label: str, message: str) -> dict:
        started = time.perf_counter()
        try:
            resp = await client.post(
                "/chat", json={"message": message, "user_id": owner})
            ok = resp.status_code == 200
            payload = resp.json() if ok else {}
            if not isinstance(payload, dict):
                payload, ok = {}, False
        except Exception as exc:  # noqa: BLE001 - type only, no URL/token leak
            print(f"  ❌ {label}: {safe_type_name(exc)}")
            results.append((label, False, 0))
            return {}
        ms = round((time.perf_counter() - started) * 1000)
        results.append((label, ok, ms))
        print(f"  {'✅' if ok else '❌'} {label}: status={resp.status_code} "
              f"{ms}ms reply={reply_len(payload)} chars")
        return payload

    # One pooled client for the whole run (the old script opened a fresh
    # session per request and imported aiohttp, which is not a dependency).
    async with httpx.AsyncClient(
            base_url=validated_base(), headers=auth_headers(),
            timeout=60.0) as client:
        try:
            health = await client.get("/health")
            print(f"🏥 health status={health.status_code}")
        except Exception as exc:  # noqa: BLE001
            print(f"❌ health: {safe_type_name(exc)}")
            return 1

        print(f"🧪 marker={inert(marker)} owner={inert(owner)} turns={turns}")
        await chat(client, "buffer-1", f"[{marker}] Привет, это ручной smoke-тест.")
        await chat(client, "buffer-2", f"[{marker}] Что ты умеешь?")
        await chat(client, "recall", f"Что означает маркер {marker}?")

        parallel = await asyncio.gather(*(
            chat(client, f"parallel-{i}", f"[{marker}] параллельный запрос {i}")
            for i in range(5)))
        del parallel

        for i in range(turns):
            await chat(client, f"summary-turn-{i + 1}",
                       f"[{marker}] ход {i + 1}: расскажи о проекте Graphiti")
        await chat(client, "summary-recall", f"Что мы обсуждали по маркеру {marker}?")

        await chat(client, "correction-1",
                   f"[{marker}] тестовый факт: объект {marker} синий")
        await chat(client, "correction-2",
                   f"[{marker}] исправление: объект {marker} НЕ синий, он зелёный")
        await chat(client, "correction-check",
                   f"Какого цвета объект {marker}?")

    failed = [label for label, ok, _ in results if not ok]
    total_ms = sum(ms for _, _, ms in results)
    print(f"🎯 {len(results) - len(failed)}/{len(results)} ok, "
          f"avg {total_ms // max(len(results), 1)}ms"
          + (f", failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-real-memory", action="store_true",
                        help="acknowledge writes into the owner's real memory")
    parser.add_argument("--turns", default=12,
                        type=lambda v: bounded_int(v, lo=1, hi=30, name="turns"),
                        help="summary turns, 1..30 (default 12)")
    args = parser.parse_args()
    require_real_memory_ack(args.allow_real_memory, "chat_memory_v2")
    try:
        return asyncio.run(run(args.turns))
    except RuntimeError as exc:
        safe_stderr_print(f"❌ {safe_type_name(exc)}")
        return 1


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
