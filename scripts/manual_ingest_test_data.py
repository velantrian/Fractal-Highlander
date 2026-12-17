#!/usr/bin/env python3
"""Manual retrieval fixture loader.

Fixtures deliberately land in the real knowledge/personal/project scopes
so retrieval can find them there. That pollutes the owner's memory with
invented facts about invented people, so it requires an explicit
--allow-real-scopes flag; without it nothing is written.
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, owner_id, safe_type_name, safe_stderr_print  # noqa: E402

TEST_DATA = [
    ("knowledge", "company_profile", "Лена — дизайнер с опытом создания контент-стратегий."),
    ("personal", "recent_update", "Лена не занимается контентом уже полгода и переключилась на дизайн интерфейсов."),
    ("project", "team_update", "Женя — backend-разработчик с опытом Python и микросервисов."),
    ("personal", "personality_analysis", "Архетипы Марка: Воин, Маг, Целитель."),
    ("project", "tech_docs", "Fractal Memory использует Neo4j и Graphiti для графовой памяти."),
]


async def main() -> None:
    from core.graphiti_client import get_graphiti_client
    from knowledge.ingest import ingest_text_document

    graphiti = await get_graphiti_client().ensure_ready()
    owner = owner_id()
    print(f"🚀 Loading manual retrieval fixtures into REAL scopes for owner={inert(owner)}")
    for index, (group_id, source, text) in enumerate(TEST_DATA, 1):
        result = await ingest_text_document(
            graphiti, text, source_description=source,
            user_id=owner, group_id=group_id)
        result = result if isinstance(result, dict) else {}
        print(f"{index}/{len(TEST_DATA)} {inert(source)} [{inert(group_id)}] "
              f"status={inert(result.get('status'))} "
              f"added={result.get('added', 0)} skipped={result.get('skipped', 0)}")
        await asyncio.sleep(0.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-real-scopes", action="store_true",
                        help="write fixtures into knowledge/personal/project")
    args = parser.parse_args()
    if not args.allow_real_scopes:
        safe_stderr_print("Refusing to write fixtures into real memory scopes without "
              "--allow-real-scopes.")
        raise SystemExit(2)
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
