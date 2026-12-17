#!/usr/bin/env python3
"""Manual upload+chat concurrency probe against a running API.

No runtime pip installs, no in-process TestClient fallback (the old one
imported a nonexistent ``api.app``): if the server is not reachable the
script says so and exits. Upload ingests into the owner's real memory,
so --allow-real-memory is required; the document is a deterministic
synthetic text carrying a unique marker. Job polling has a deadline --
the old loop waited forever on a stuck job.
"""
import argparse
import asyncio
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _api_client import (  # noqa: E402
    safe_stderr_print,
    safe_type_name,
    auth_headers, bounded_int, inert, owner_id, reply_len,
    require_real_memory_ack, validated_base,
)

_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


async def run(size: int, chats: int, deadline_s: int) -> int:
    import httpx

    marker = f"manual-upload-{uuid4().hex[:12]}"
    owner = owner_id()
    line = f"Synthetic stability document {marker}. "
    text = (line * (size // len(line) + 1))[:size]

    async with httpx.AsyncClient(
            base_url=validated_base(), headers=auth_headers(),
            timeout=60.0) as client:
        health = await client.get("/health")
        print(f"🏥 health status={health.status_code} "
              f"marker={inert(marker)} owner={inert(owner)} size={size}")
        if health.status_code != 200:
            safe_stderr_print("❌ server not healthy; not uploading")
            return 1

        resp = await client.post(
            "/upload",
            files={"file": (f"{marker}.txt", text, "text/plain")},
            data={"source_description": marker, "memory_type": "knowledge",
                  "user_id": owner})
        if resp.status_code != 200:
            safe_stderr_print(f"❌ upload status={resp.status_code}")
            return 1
        job_id = resp.json().get("job_id") if isinstance(resp.json(), dict) else None
        if not isinstance(job_id, str) or not _JOB_ID.match(job_id):
            safe_stderr_print("❌ upload returned no usable job_id")
            return 1
        print(f"⬆️ upload job={inert(job_id)}")

        async def chat(i: int) -> bool:
            try:
                r = await client.post("/chat", json={
                    "message": f"[{marker}] сообщение {i} во время загрузки",
                    "user_id": owner})
                print(f"  💬 chat {i}: status={r.status_code} "
                      f"reply={reply_len(r.json() if r.status_code == 200 else {})} chars")
                return r.status_code == 200
            except Exception as exc:  # noqa: BLE001
                print(f"  ❌ chat {i}: {safe_type_name(exc)}")
                return False

        chat_ok = await asyncio.gather(*(chat(i) for i in range(1, chats + 1)))

        deadline = time.monotonic() + deadline_s
        stage = None
        while time.monotonic() < deadline:
            status_resp = await client.get(f"/upload/status/{job_id}")
            payload = status_resp.json() if status_resp.status_code == 200 else {}
            stage = payload.get("stage") if isinstance(payload, dict) else None
            print(f"  ⏳ job stage={inert(stage)}")
            if stage in {"done", "error"}:
                break
            await asyncio.sleep(1)
        else:
            safe_stderr_print(f"❌ job did not finish within {deadline_s}s "
                  f"(last stage={inert(stage)})")
            return 1

    ok = stage == "done" and all(chat_ok)
    print(f"🎯 upload={inert(stage)} chats {sum(chat_ok)}/{len(chat_ok)} ok")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-real-memory", action="store_true",
                        help="acknowledge ingestion into the owner's real memory")
    parser.add_argument("--size", default=25000,
                        type=lambda v: bounded_int(v, lo=100, hi=200000, name="size"))
    parser.add_argument("--chats", default=3,
                        type=lambda v: bounded_int(v, lo=1, hi=10, name="chats"))
    parser.add_argument("--deadline", default=300,
                        type=lambda v: bounded_int(v, lo=5, hi=1800, name="deadline"))
    args = parser.parse_args()
    require_real_memory_ack(args.allow_real_memory, "test_upload_chat_stability")
    try:
        return asyncio.run(run(args.size, args.chats, args.deadline))
    except Exception as exc:  # noqa: BLE001
        safe_stderr_print(f"❌ {safe_type_name(exc)}: {inert(str(exc))}")
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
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
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
