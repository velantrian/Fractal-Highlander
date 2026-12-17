# 🏔️ Fractal Highlander — установка и окружение

[English version](INSTALLATION.md)

Fractal Highlander — **исследовательская песочница**, не production.
Основа — контракты: память, суть, provenance, verifier, Observer,
границы разрешений. Каждая база ниже **опциональна и заменяема,
выбирается под развёртывание**; ни одна не является главным путём.

## 🧰 Требования

- Python 3.12 (разработка и тесты на 3.12.3)
- `git`, `make`
- ~1 ГБ диска под виртуальное окружение; целевой запас RAM ~2 ГБ для
  параллельных тестовых циклов (полный contract suite тяжёлый)

## 📥 Клонирование и создание окружения

```bash
git clone https://github.com/velantrian/Fractal-Highlander.git
cd Fractal-Highlander
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt -r requirements-lab.txt
```

- `requirements.txt` — runtime: FastAPI/uvicorn, pydantic, pytest,
  Graphiti core, драйвер Neo4j, клиенты OpenAI/httpx.
- `requirements-lab.txt` — только лаборатория: `ladybug==0.20.3`
  (поверхность LadybugDB + SQLite).

## ✅ Проверка установки

```bash
make test-lab PYTHON=.venv/bin/python        # LadybugDB + SQLite, 311 passed 2026-12-17
make test-contracts PYTHON=.venv/bin/python  # contract suite, тяжёлый
make test-collect PYTHON=.venv/bin/python    # только сбор тестов
```

**Чеклист проверки**

- [ ] Python 3.12 и venv созданы
- [ ] Зависимости установлены без ошибок
- [ ] `make test-lab` проходит (311 passed 2026-12-17)
- [ ] База выбрана явно; ни одна не обязательна

Последний полный contract перед снимком 2026-12-17: **42 450 passed /
1 failed**; полный зелёный не заявляется.

## 🧩 Выбор базы (все опциональны)

| База | Установка | Заметки |
|---|---|---|
| 🐞 LadybugDB | `pip install ladybug==0.20.3` (в `requirements-lab.txt`) | Встроенный колоночный граф, Cypher, текущий лабораторный путь с SQLite. Живой наследник KuzuDB. |
| 🗄️ SQLite | встроен в Python | Один файл: реестр, факты, квитанции. Лабораторная пара с LadybugDB. |
| 🐘 PostgreSQL + pgvector | системный пакет + `CREATE EXTENSION vector;` | Достойная опция взрослого развёртывания: транзакции, много пользователей, факты и эмбеддинги в одной базе. |
| 🕸️ Neo4j | сервер + `pip install "neo4j>=5.26,<6"` (в `requirements.txt`) | Опциональный внешний граф, Cypher. Не главный путь и не блокер. |
| 📊 Graphiti | `pip install graphiti_core==0.29.3` (в `requirements.txt`) | Опциональная эпизодическая граф-память. Унаследованные runtime-пути ещё ссылаются на него. |
| 🐛 KuzuDB | `pip install kuzu==0.11.3` | Опционально для того, кто хочет, честно **заархивирован** — см. ниже. |

## 🐛 KuzuDB: как работает и как ставится

Kuzu (KuzuDB) — **встроенная графовая база свойств**: работает внутри
процесса приложения, как SQLite или DuckDB, без сервера. Реализует
язык запросов **Cypher** (диалект openCypher), хранит данные в
**колоночном дисковом формате**, спроектирована для аналитических
графовых нагрузок — многошаговых обходов и поиска паттернов. Узлы и
связи несут типизированные свойства; связи направленные и
первоклассные. Биндинги: Python, Node.js, Rust, Go, Java, C/C++, WASM.

```bash
pip install kuzu==0.11.3
```

```python
import kuzu
db = kuzu.Database("./example_db")
conn = kuzu.Connection(db)
conn.execute("CREATE NODE TABLE Person(name STRING, age INT64, PRIMARY KEY(name))")
conn.execute("CREATE (:Person {name: 'Alice', age: 30})")
print(conn.execute("MATCH (p:Person) RETURN p.name, p.age").get_as_df())
```

**Статус архивации честно:** upstream заархивирован 2025-10-10; версия
**0.11.3** финальная, расширения `algo`, `fts`, `json`, `vector`
включены в пакет. Команду приобрела Apple (соглашение 2025-10-09,
публично через EU filings в феврале 2026). Выпущенные пакеты работают
и ставятся, но исправлений и функций от авторов больше не будет,
поддержка не обещается. Фиксируйте `kuzu==0.11.3` явно. Есть
community-форки; **LadybugDB** — активно развивающийся наследник с той
же философией embedded + columnar + Cypher и лабораторный путь этого
проекта. Документация сохранилась на kuzudb.github.io/docs.

Источники: страница PyPI `kuzu` (пометка archived), история KuzuDB у
LadybugDB, обзор KuzuDB у PuppyGraph.

## ⚠️ Честные ограничения

- Semantic verifier/NLI в runtime пока нет; парафраз честно
  возвращает `UNKNOWN` вместо ложного `CONFIRMED`.
- Точечные контракты Crystal/Titan/Mentaury и Observer stage log —
  контуры песочницы, **0% подключено в runtime**.
- Same-script homoglyph skeleton и эвристические капы остаются зонами
  суждения.
- Базы — сменные инструменты; основа — контракты.
