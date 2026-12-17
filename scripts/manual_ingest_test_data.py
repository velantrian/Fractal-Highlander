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

from _diagnostics import inert, owner_id, safe_type_name  # noqa: E402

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
        print("Refusing to write fixtures into real memory scopes without "
              "--allow-real-scopes.", file=sys.stderr)
        raise SystemExit(2)
    try:
        asyncio.run(main())
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
