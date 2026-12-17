#!/usr/bin/env python3
"""
Диагностика проблем с загрузкой документов.
Запуск: python scripts/diagnose.py
"""

import asyncio
import os
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from _diagnostics import inert  # noqa: E402

# A hung provider/driver must not hang diagnostics forever (fast answer
# first, bounded check after). A timed-out add_episode may still land
# server-side, but only inside its isolated diagnostic group.
_TIMEOUT_S = 30.0
_BLANK = frozenset("\u2800\u303f\u3164\u115f\u1160\u17b4\u17b5\u034f\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mc viramas / musical stems: "sk-abc"+U+A9C0 was a twin credential.
from core.driver_bounds import bounded_await
from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name, safe_stderr_print

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _clean_env(value):
    """Visible env value or None: an invisible-only key is not set, and
    an invisible suffix must not silently mint a different credential."""
    if type(value) is not str:
        return None
    cleaned = value.strip()
    if not cleaned or inert(cleaned) == "?":
        return None
    if any(char in _BLANK or char in _MC_VIRAMAS or char in _FORMAT_MN
           or "\ufe00" <= char <= "\ufe0f"
           or "\U000e0100" <= char <= "\U000e01ef"
           or unicodedata.category(char) in {"Co", "Cn", "Cf", "Cc", "Me"}
           # Non-ASCII space separators render as a plain space yet
           # mint a twin credential (same rule as _diagnostics).
           or (char != " "
               and unicodedata.category(char) in {"Zs", "Zl", "Zp"})
           for char in cleaned):
        return None
    if not any(unicodedata.category(char)[0] in "LN"
               or unicodedata.category(char) == "So"
               for char in cleaned):
        return None  # bare "$"/"+" attested a phantom credential
    return cleaned

from dotenv import load_dotenv
load_dotenv()


def _real_isinstance(value, types) -> bool:
    # Raw isinstance() consults a hostile __class__ property: one
    # raising KeyboardInterrupt/SystemExit/custom BaseException
    # escaped check_openai verbatim with its secret message
    # (2026-12-17 probe). Real type only, like _diagnostics.
    return issubclass(type(value), types)


def _embedding_dim(embedding):
    """Real dimension or None: a list subclass __len__ forged 1536
    over an empty list and attested a working embedding."""
    if _real_isinstance(embedding, list):
        dim = list.__len__(embedding)
    elif _real_isinstance(embedding, tuple):
        dim = tuple.__len__(embedding)
    else:
        return None
    return dim if 1 <= dim <= 100_000 else None

async def check_openai():
    """Проверка OpenAI API"""
    print("\n=== Проверка OpenAI API ===")
    api_key = _clean_env(os.getenv("OPENAI_API_KEY"))
    if not api_key:
        print("❌ OPENAI_API_KEY не установлен!")
        return False
    
    print("✓ OPENAI_API_KEY установлен (значение скрыто)")
    
    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=api_key)
        # bounded_await, not wait_for (2026-12-16 probe): a provider
        # swallowing CancelledError attested a forged success / hung
        # past the budget; the abandoned call is discarded.
        resp = await bounded_await(
            client.embeddings.create(
                input=["test"], model="text-embedding-3-small"),
            _TIMEOUT_S)
        data = resp.data
        if _real_isinstance(data, list):
            item = list.__getitem__(data, 0)
        elif _real_isinstance(data, tuple):
            item = tuple.__getitem__(data, 0)
        else:
            raise RuntimeError("unexpected embedding shape")
        dim = _embedding_dim(item.embedding)
        if dim is None:
            raise RuntimeError("unexpected embedding shape")
        print(f"✓ OpenAI embeddings работают! Размерность: {dim}")
        return True
    except asyncio.CancelledError:
        raise  # genuine outer cancellation (bounded_await contract)
    except BaseException as e:  # noqa: BLE001 - forged KI/SE must fail closed
        # except Exception let a hostile resp.data/embedding property
        # raising KeyboardInterrupt/SystemExit/custom BaseException
        # escape check_openai verbatim instead of returning False
        # (2026-12-17 probe, secret in message).
        print(f"❌ Ошибка OpenAI: {safe_type_name(e)}")
        return False

async def check_neo4j():
    """Проверка Neo4j"""
    print("\n=== Проверка Neo4j ===")
    uri = _clean_env(os.getenv("NEO4J_URI"))
    user = _clean_env(os.getenv("NEO4J_USER"))
    password = _clean_env(os.getenv("NEO4J_PASSWORD"))
    
    if not all([uri, user, password]):
        print("❌ NEO4J_URI/USER/PASSWORD не установлены!")
        return False
    
    print(f"✓ Neo4j настройки заданы (user={inert(user)})")  # URI may embed credentials; never print it
    
    try:
        from neo4j import AsyncGraphDatabase
        driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        try:
            async def _probe():
                async with driver.session() as session:
                    result = await session.run("RETURN 1 AS test")
                    return await result.single()

            record = await bounded_await(_probe(), _TIMEOUT_S)
            print(f"✓ Neo4j подключение работает! Тест: {inert(record['test'])}")
        finally:
            await bounded_await(driver.close(), _TIMEOUT_S)
        return True
    except asyncio.CancelledError:
        raise  # genuine outer cancellation (bounded_await contract)
    except BaseException as e:  # noqa: BLE001 - forged KI/SE must fail closed
        # Same mirror as check_openai: sync driver.close() in the
        # finally and record['test'] are provider/driver code; a
        # forged BaseException escaped instead of returning False.
        print(f"❌ Ошибка Neo4j: {safe_type_name(e)}")
        return False

async def check_graphiti():
    """Проверка Graphiti add_episode"""
    print("\n=== Проверка Graphiti add_episode ===")
    
    try:
        from core.graphiti_client import get_graphiti_client
        from datetime import datetime, timezone
        
        client = get_graphiti_client()
        graphiti = await bounded_await(
            client.ensure_ready(), _TIMEOUT_S)
        print("✓ Graphiti клиент инициализирован")
        
        # Пробуем добавить тестовый эпизод
        print("  Добавляем тестовый эпизод...")
        # Isolated group: a diagnostic write must never land in the default
        # memory scope, even if cleanup below fails (2026-12-15).
        import uuid as _uuid
        diag_group = f"diagnostic-{_uuid.uuid4().hex[:12]}"
        episode_result = await bounded_await(
            graphiti.add_episode(
                name="Diagnostic Test",
                episode_body="This is a diagnostic test episode",
                source_description="diagnostic",
                reference_time=datetime.now(timezone.utc),
                group_id=diag_group,
            ), _TIMEOUT_S)
        print("✓ add_episode работает!")
        
        # Удаляем тестовый эпизод
        driver = graphiti.driver
        episode_uuid = _clean_env(
            getattr(getattr(episode_result, "episode", None), "uuid", None))
        if not episode_uuid or any(c.isspace() for c in episode_uuid):
            raise RuntimeError("Cannot safely clean diagnostic episode without exact UUID")
        await bounded_await(
            driver.execute_query(
                "MATCH (e:Episodic {uuid: $uuid, group_id: $gid}) DETACH DELETE e",
                uuid=episode_uuid, gid=diag_group,
            ), _TIMEOUT_S)
        print("✓ Тестовый эпизод удалён")
        return True

    except asyncio.CancelledError:
        raise  # genuine outer cancellation (bounded_await contract)
    except BaseException as e:  # noqa: BLE001 - forged KI/SE must fail closed
        # get_graphiti_client()/ensure_ready()/add_episode()/
        # execute_query() are sync calls before bounded_await and
        # graphiti.driver/episode are sync attribute reads: a forged
        # BaseException escaped instead of returning False, and the
        # diagnostic episode cleanup was skipped silently.
        print(f"❌ Ошибка Graphiti: {safe_type_name(e)}")  # no traceback: may embed credentials
        return False

async def main():
    print("=" * 60)
    print("ДИАГНОСТИКА FRACTAL MEMORY")
    print("=" * 60)
    
    openai_ok = await check_openai()
    neo4j_ok = await check_neo4j()
    
    if openai_ok and neo4j_ok:
        graphiti_ok = await check_graphiti()
    else:
        print("\n⚠️ Пропускаем проверку Graphiti из-за предыдущих ошибок")
        graphiti_ok = False
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ:")
    print(f"  OpenAI:   {'✓' if openai_ok else '❌'}")
    print(f"  Neo4j:    {'✓' if neo4j_ok else '❌'}")
    print(f"  Graphiti: {'✓' if graphiti_ok else '❌'}")
    print("=" * 60)
    
    if not all([openai_ok, neo4j_ok, graphiti_ok]):
        print("\n💡 Рекомендации:")
        if not openai_ok:
            print("  - Проверьте OPENAI_API_KEY в .env файле")
            print("  - Убедитесь, что ключ действителен и имеет баланс")
        if not neo4j_ok:
            print("  - Проверьте, что Neo4j запущен (docker-compose up -d)")
            print("  - Проверьте NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD в .env")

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
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
