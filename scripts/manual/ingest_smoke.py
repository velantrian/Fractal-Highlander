#!/usr/bin/env python3
"""Manual ingest smoke test in an isolated group (never personal/project).

The upload-job half only exercises job lifecycle: run_ingest_job resolves
memory_type to a real scope, so a smoke test must not call it.
"""
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _diagnostics import bounded, owner_id  # noqa: E402
from api import create_upload_job, delete_upload_job, get_upload_job  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print
from knowledge.ingest import ingest_text_document  # noqa: E402


async def test_ingest() -> None:
    graphiti = await get_graphiti_client().ensure_ready()
    group_id = f"manual-smoke-{uuid4().hex}"
    result = await ingest_text_document(
        graphiti,
        "Тестовый документ для проверки ingest",
        source_description="manual_smoke",
        user_id=owner_id(),
        group_id=group_id,
    )
    print(f"Direct ingest into isolated group {group_id}:", bounded(result))
    print("Group is retained for inspection; remove it via the erasure path.")

    job_id = create_upload_job()
    try:
        print(f"Created job: {job_id}")
        print("Job status:", bounded(get_upload_job(job_id)))
    finally:
        delete_upload_job(job_id)


if __name__ == "__main__":
    try:
        asyncio.run(test_ingest())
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
