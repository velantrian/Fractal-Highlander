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
from core.text_utils import safe_type_name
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
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
