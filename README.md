<p align="center">
  🇬🇧 <a href="#-english"><b>English</b></a> &nbsp;·&nbsp; 🇷🇺 <a href="#-русский"><b>Русский</b></a>
</p>

<p align="center"><sub>🌐 Language: 🇬🇧 English · 🇷🇺 Русский — both versions live in this file.</sub></p>

<p align="center">
  <img src="assets/logo.webp" width="220" alt="Fractal Highlander fixed project logo" />
</p>

<p align="center">
  <img src="assets/highlander-landscape.svg" width="100%" alt="Fractal Highlander storybook landscape: Caucasus mountains, a stone village and watchtower, a great tree, a spring, a highlander warrior, a craftsman and children" />
</p>

<p align="center"><sub>🏔️🌳💧 <b>A mountain village of memory:</b> peaks, a watchtower, a great tree and a living spring — the warrior guards the boundary, the craftsman makes the tools, and the children grow toward the future.<br>
🏔️🌳💧 <b>Горное селение памяти:</b> вершины, сторожевая башня, большое дерево и живой родник — воин охраняет границу, ремесленник создаёт инструменты, а дети растут навстречу будущему.</sub></p>

# 🏔️ FRACTAL HIGHLANDER

> 🧠 **External memory, graph and evidence for replaceable LLMs.**
>
> **Why:** An LLM should not hold everything in its context window or guess graph paths from text. Highlander keeps the map outside the model: memory, essence, provenance, verifier, Observer and permission boundaries are the foundation. Graphiti, Neo4j, LadybugDB, SQLite and other databases are replaceable tools a person or system uses as needed — not the foundation and not the project's identity.
>
> **Example:** The Observer holds the essence and chooses where to look; retrieval returns a small evidence subgraph; the LLM answers from that packet; derivation verification checks the trace — or honestly returns `UNKNOWN`.
>
> **Scope:** Research sandbox. **Not production. Not a claim of consciousness, personality or autonomous authority.**

[🤖 START HERE for AI agents](START_HERE.md) · [🧭 Architecture](docs/ARCHITECTURE.md) · [👁️ Observer](docs/OBSERVER.md) · [📚 Documentation](docs/README.md) · [🗺️ System overview](SYSTEM_OVERVIEW.md)

---

## 🇬🇧 English

### 👋 In 60 seconds

```text
👤 question
   ↓
👁️ Observer — essence, goal, map, where to look
   ↓
🧭 router + planner — budget, scope, permissions
   ↓
🕸️ replaceable graph / registry tools (as needed)
   ↓
📦 small evidence packet with provenance
   ↓
🤖 replaceable LLM — voice and reasoning
   ↓
✅ verifier / derivation trace  or  ❓ UNKNOWN
```

The LLM is not the memory. It is a replaceable voice and reasoning engine. Memory, graph state, provenance and permission boundaries live outside the weights, so changing the model does not erase the system.

### 🏔️ The highlander image

Like a Caucasian mountain village in a storybook valley, Highlander is built to endure weather, remember paths and pass knowledge between generations:

- 🏔️ **Mountains** — the graph landscape: peaks, passes and paths that must be computed, not guessed.
- 🗼 **Watchtower / Observer** — the lookout who holds the essence of the valley and chooses where to look.
- 🌳 **Great tree** — memory with roots in provenance and branches of experience.
- 💧 **Spring** — the living source: evidence must flow from a real source, not from repetition.
- ⚔️ **Warrior** — boundaries, permissions and HALT: what must not be crossed without authority.
- 🔨 **Craftsman** — tools, tests and patient repair at the root of every error.
- 🌱 **Children** — growth from the small: new experience, honestly recorded, becomes tomorrow's path.

This is an image and a design metaphor, not a claim of consciousness or production readiness. The landscape above is an original SVG illustration created for this repository; the fixed project logo above remains unchanged.

### 🧭 Where to start

| Who you are | Start here |
|---|---|
| 👤 Human | This README, then [📚 Documentation](docs/README.md) |
| 🤖 New AI or agent | [`START_HERE.md`](START_HERE.md) — reading order, rules, boundaries; then [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md) |
| 🔍 Reviewer / auditor | [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md) — unsolved problem, audit questions, success/failure criteria |

### 🧱 Architecture

| Layer | Role |
|---|---|
| 👁️ **Observer** *(experimental)* | Holds gist, goal, index/map, open questions and contradictions; selects where to look instead of loading everything |
| 🧠 **Memory / essence** | The foundation: what is remembered, its gist, goal, map and open questions |
| 🧰 **Replaceable tools** | Graphiti, Neo4j, LadybugDB, SQLite and other databases are tools used as needed — not the foundation, not the identity |
| 🔎 **Retrieval** | Scoped recall over memory, documents and graph neighbourhoods |
| 🧾 **Provenance** | Source, time, owner/scope and status for every claim; repetition is not evidence |
| ✅ **Verifier** | Literal evidence plus traceable derivation; no trace, no confirmation |
| 🛑 **Permissions / HALT** | Explicit action boundaries; analysis may continue when action must stop |

**Foundation principle (owner, 2026-12-15):** Fractal is not built on Graphiti or Neo4j. Its foundation is memory, essence, provenance, verifier, Observer and permission boundaries. Graphiti, Neo4j, LadybugDB, SQLite and other databases are different tools a person or system uses as needed. **As-is honesty:** the current HTTP/MCP runtime (`app.py`, `core/config.py`, Docker) still uses Graphiti + Neo4j as its present tool; LadybugDB + SQLite is a lab toolset (`src/fractal_lab/`). **Target:** tool-agnostic contracts, so tools can be swapped without changing Fractal's identity.

### 🧪 Status, honestly

| Area | State |
|---|---|
| Contract tests | **1,930 passed twice** in the latest autonomous run |
| Lab tests | **55 passed** (LadybugDB + SQLite) |
| False confirmations | **0 / 8,416** on the Duet stress corpus after root fixes |
| Derivation benchmark | **276 / 3,150** confirmed with trace; **0** false on distorted/invented controls |
| Observer | Experimental; its effect must be proven by comparison tests |
| Production | ❌ Not production, no live authority, no external actions by default |

Numbers are sandbox measurements, not readiness percentages and not proof of consciousness.

### 🚀 Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-lab.txt
make test
```

Contract only: `make test-contracts` · Lab only: `make test-lab`

Copy `.env.example` to a local `.env` if an experiment needs provider keys. Never commit `.env`, tokens or private corpora.

### 📁 Structure

```text
fractal-highlander/
├── core/             # memory, graph, verifier, observer, provenance, guards
├── api/              # HTTP surface
├── mcp_server/       # MCP boundary
├── layers/           # L1 / L2 / L3 memory views
├── experience/       # experience episodes and lessons
├── knowledge/        # knowledge ingestion and retrieval
├── src/fractal_lab/  # LadybugDB + SQLite lab
├── tests/            # contract, lab, integration, regression tests
├── assets/           # original SVG landscape illustration
└── docs/             # bilingual architecture and research notes
```

### 🔐 Safety and provenance

- Retrieved does not mean verified.
- Repeated does not mean true.
- Model synthesis is never quoted as the owner's words.
- `UNKNOWN` is an honest answer.
- Secrets, private corpora, caches, virtual environments and large raw experiment results are excluded from repository snapshots.
- The fixed project logo is unchanged and kept separately from this original landscape illustration; binary assets may travel separately from text snapshots.

### 🗺️ Roadmap

1. Prove or reject the Observer effect on long-context and graph tasks.
2. Strengthen typed graph operators so LLMs call computation instead of guessing paths.
3. Improve semantic derivation without weakening false-confirmation controls.
4. Keep memory update, erasure, owner isolation and provenance under regression tests.
5. Only after evidence, decide what leaves the sandbox.

---

## 🇷🇺 Русский

### 👋 За 60 секунд

```text
👤 вопрос
   ↓
👁️ Observer — суть, цель, карта, куда смотреть
   ↓
🧭 router + planner — бюджет, scope, разрешения
   ↓
🕸️ сменные инструменты графа / реестра (по необходимости)
   ↓
📦 маленький пакет доказательств с provenance
   ↓
🤖 сменная LLM — голос и рассуждение
   ↓
✅ verifier / trace вывода  или  ❓ UNKNOWN
```

LLM — не память. Это сменный голос и двигатель рассуждения. Память, состояние графа, происхождение и границы разрешений живут вне весов, поэтому смена модели не стирает систему.

### 🏔️ Образ горца

Как кавказское горное селение в сказочной долине, Highlander строится так, чтобы выдерживать непогоду, помнить тропы и передавать знание между поколениями:

- 🏔️ **Горы** — ландшафт графа: вершины, перевалы и пути, которые нужно вычислять, а не угадывать.
- 🗼 **Сторожевая башня / Observer** — наблюдатель, который держит суть долины и выбирает, куда смотреть.
- 🌳 **Большое дерево** — память с корнями в provenance и ветвями опыта.
- 💧 **Родник** — живой источник: доказательство должно течь из реального источника, а не из повторов.
- ⚔️ **Воин** — границы, разрешения и HALT: что нельзя пересекать без полномочия.
- 🔨 **Ремесленник** — инструменты, тесты и терпеливый ремонт каждой ошибки в корне.
- 🌱 **Дети** — рост из малого: новый опыт, честно записанный, становится завтрашней тропой.

Это образ и проектная метафора, а не заявление о сознании или production-готовности. Пейзаж выше — оригинальная SVG-иллюстрация, созданная для этого репозитория; зафиксированный логотип проекта остаётся отдельным и неизменным.

### 🧭 С чего начать

| Кто вы | Начать здесь |
|---|---|
| 👤 Человек | Этот README, затем [📚 Документация](docs/README.md) |
| 🤖 Новый ИИ или агент | [`START_HERE.md`](START_HERE.md) — порядок чтения, правила, границы; затем [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md) |
| 🔍 Рецензент / аудитор | [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md) — нерешённая проблема, вопросы аудита, критерии успеха/провала |

### 🧱 Архитектура

| Слой | Роль |
|---|---|
| 👁️ **Observer** *(экспериментально)* | Держит суть, цель, индекс/карту, открытые вопросы и противоречия; выбирает, куда смотреть, вместо загрузки всего |
| 🧠 **Память / суть** | Основа: что помнится, суть, цель, карта и открытые вопросы |
| 🧰 **Сменные инструменты** | Graphiti, Neo4j, LadybugDB, SQLite и другие базы — инструменты по необходимости, не фундамент и не идентичность |
| 🔎 **Retrieval** | Scoped recall по памяти, документам и окрестностям графа |
| 🧾 **Provenance** | Источник, время, владелец/scope и статус каждого утверждения; повтор не является доказательством |
| ✅ **Verifier** | Буквальные доказательства и трассируемый вывод; нет trace — нет подтверждения |
| 🛑 **Permissions / HALT** | Явные границы действий; анализ может продолжаться, когда действие должно остановиться |

**Принцип основы (владелец, 2026-12-15):** Fractal не строится на Graphiti или Neo4j. Его основа — память, суть, provenance, verifier, Observer и границы разрешений. Graphiti, Neo4j, LadybugDB, SQLite и другие базы — разные инструменты, которыми человек или система пользуются по необходимости. **Честно as-is:** текущий HTTP/MCP runtime (`app.py`, `core/config.py`, Docker) пока использует Graphiti + Neo4j как нынешний инструмент; LadybugDB + SQLite — лабораторный набор инструментов (`src/fractal_lab/`). **Цель:** tool-agnostic контракты, чтобы инструменты менялись без смены идентичности Fractal.

### 🧪 Статус честно

| Область | Состояние |
|---|---|
| Contract-тесты | **1 930 passed дважды** в последнем автономном прогоне |
| Lab-тесты | **55 passed** (LadybugDB + SQLite) |
| Ложные подтверждения | **0 / 8 416** на Duet stress corpus после исправлений в корне |
| Derivation benchmark | **276 / 3 150** подтверждено с trace; **0** ложных на искажённых/выдуманных контролях |
| Observer | Экспериментально; эффект нужно доказать сравнительными тестами |
| Production | ❌ Не production, нет live authority, внешних действий по умолчанию нет |

Цифры — измерения песочницы, не проценты готовности и не доказательство сознания.

### 🚀 Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-lab.txt
make test
```

Только contract: `make test-contracts` · Только lab: `make test-lab`

Если эксперименту нужны ключи провайдеров, скопируйте `.env.example` в локальный `.env`. Никогда не коммитьте `.env`, токены и приватные корпуса.

### 📁 Структура

```text
fractal-highlander/
├── core/             # память, граф, verifier, observer, provenance, guards
├── api/              # HTTP-поверхность
├── mcp_server/       # MCP-граница
├── layers/           # L1 / L2 / L3 представления памяти
├── experience/       # эпизоды опыта и уроки
├── knowledge/        # ingestion и retrieval знаний
├── src/fractal_lab/  # лаборатория LadybugDB + SQLite
├── tests/            # contract, lab, integration, regression тесты
├── assets/           # оригинальная SVG-иллюстрация пейзажа
└── docs/             # двуязычная архитектура и исследовательские заметки
```

### 🔐 Безопасность и provenance

- Найдено не значит проверено.
- Повторено не значит истинно.
- Синтез модели никогда не цитируется как слова владельца.
- `UNKNOWN` — честный ответ.
- Секреты, приватные корпуса, кэши, виртуальные окружения и большие сырые результаты экспериментов исключаются из снимков репозитория.
- Зафиксированный логотип проекта не изменён и хранится отдельно от этой оригинальной иллюстрации пейзажа; бинарные активы могут переноситься отдельно от текстовых снимков.

### 🗺️ Roadmap

1. Доказать или отвергнуть эффект Observer на длинном контексте и графовых задачах.
2. Усилить typed graph operators, чтобы LLM вызывала вычисление, а не угадывала пути.
3. Улучшить семантический вывод без ослабления контроля ложных подтверждений.
4. Держать обновление памяти, erasure, owner isolation и provenance под regression-тестами.
5. Только после доказательств решать, что выходит из песочницы.

---

<p align="center"><b>One memory. Many replaceable models. Evidence before confirmation.</b><br>
<b>Одна память. Много сменных моделей. Доказательство раньше подтверждения.</b></p>


---

## 🧾 Technical appendix / Технический appendix

## 💾 Видимость сохранения (persist outcome)

Ответ `/chat` приходит **до** того, как фоновая запись завершилась. Поэтому ответ несёт:

- `persist_id` — идентификатор фоновой записи;
- `persist_status` — статус на момент ответа (обычно `pending`).

Финальный результат: `GET /persist/{persist_id}` (тот же API-токен) → `pending` / `persisted` / `partial` / `unconfirmed` / `failed` / `unknown`.

- ⚠️ **404 ≠ успех.** 404 значит «id неизвестен или вытеснен» (registry in-memory, максимум 1000 записей; вытесняются наименее недавно записанные/обновлённые, теряется при рестарте). Это не подтверждение записи.
- 📥 Ingest длинных документов возвращает `degraded_chunks` — число чанков, сохранённых в деградированном режиме; `> 0` означает неполное качество извлечения, а не чистый успех.
- UI опрашивает этот endpoint ограниченное время; 404, таймаут или неизвестный статус не считаются успешным сохранением.
- 📄 Длинный документ больше не помечается `persisted`, если часть чанков не сохранилась: статус берётся из `completeness` ingest (`complete` → `persisted`, `partial` → `partial`, `unconfirmed` → `unconfirmed`, `failed` → `failed`, нет сводки → `unknown` (legacy summary с `status=error` → `failed`)), а запись несёт счётчики `chunks` (`added`, `skipped_existing`, `skipped_claim_held`, `unconfirmed_existing`, `unconfirmed_writes`, `failed_chunks`, `degraded_chunks`). `skipped_claim_held` — чанк пишет другой процесс, этим вызовом не подтверждён: если других ошибок нет (или ничего не подтверждено), статус `unconfirmed`, а не `failed`. Legacy-поле `status` ingest по-прежнему `ok` при частичном/неподтверждённом результате — смотрите `completeness`. Неизвестный исход вызова Graphiti учитывается в `unconfirmed_writes`, а не считается доказанным отсутствием записи. Качество чанка сохраняется в claim и эпизоде; повтор деградировавшей или старой неподтверждённой записи не возвращает complete. Привязка агентской памяти к владельцу — STORED_FOR, не AUTHORED. Просроченный claim не освобождается автоматически: требуется независимая сверка.

### 🔄 Что теряется при перезапуске (registry в памяти)

| До рестарта | После рестарта `GET /persist/{id}` | Можно ли восстановить из хранилища |
|---|---|---|
| `pending` (запись шла) | 404 | нет: фоновая задача умерла вместе с процессом; исход чанков, начатых до рестарта, неизвестен |
| `persisted` / `partial` / `unconfirmed` / `failed` / `unknown` | 404 | частично: сохранённые эпизоды и durable attempts/claims в Neo4j могут остаться, но полного постоянного сопоставления `persist_id → outcomes` нет |

404 после рестарта не означает ни отсутствия данных, ни успеха. Постоянный registry **не включён**.

Минимальный вариант (не реализован, требует решения владельца): писать `persist_id` в уже существующий узел ingest-claim / свойства эпизода (без нового хранилища), а `GET /persist/{id}` при промахе в памяти отвечать по Neo4j: все claims `episode_created` → `persisted`; часть → `partial`; claim в состоянии «в работе» старше старта процесса → `unknown` (не `failed`). Нужен ли он, зависит от того, нужно ли клиенту узнавать исход записи после рестарта сервера.

---


### MCP strict mode

`FRACTAL_MCP_REQUIRE_READ_RECEIPT=1` enables strict read-receipt mode for `memory.remember` and `memory.upload`. Compatibility mode remains the default in `.env.example` and `mcp.json.example`.

### Retrieval terminology

Highlander retrieval is **GraphRAG-inspired** bounded retrieval. It is not **Microsoft GraphRAG / KAG / CAG**. Modes: `auto`, `basic`, `local`, `global`, `drift`. See [GRAPHRAG_RETRIEVAL.md](docs/GRAPHRAG_RETRIEVAL.md).
