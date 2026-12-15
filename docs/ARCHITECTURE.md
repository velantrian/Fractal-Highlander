# 🧭 Architecture / Архитектура

> **Foundation principle (owner, 2026-12-15):** Fractal is not built on Graphiti or Neo4j. Memory, essence, provenance, verifier, Observer and boundaries are the foundation; databases are replaceable tools. As-is runtime uses Graphiti + Neo4j as its present tool; LadybugDB + SQLite is a lab toolset; target is tool-agnostic contracts.


🇬🇧 English · 🇷🇺 Русский

## 🇬🇧 English

Fractal Highlander is a sandbox for external memory, graph computation and evidence checking around replaceable LLMs.

```mermaid
flowchart TB
    U[👤 User / question] --> O[👁️ Observer<br/>essence · goal · map]
    O --> P[🧭 Planner / router<br/>budget · scope · permissions]
    P --> G[(🕸️ replaceable graph tool)]
    P --> S[(🗄️ replaceable registry tool)]
    G --> E[📦 Evidence packet<br/>provenance · trace]
    S --> E
    E --> L[🤖 Replaceable LLM]
    L --> V{✅ Verifier}
    V -->|trace confirms| A[🗣️ Answer with evidence]
    V -->|not enough| Q[❓ UNKNOWN]
```

Principles:

- The model does not own memory; the system owns memory, graph state and provenance.
- Graph questions should call typed graph operations, not guess paths from text.
- Retrieval returns a small evidence packet, not the whole corpus.
- Confirmation requires a trace. Similarity is not confirmation.
- Graphiti, Neo4j, LadybugDB, SQLite and other databases are replaceable tools used as needed — none is the foundation or the identity of Fractal.
- Sandbox evidence is not production authorization.

## 🇷🇺 Русский

Fractal Highlander — песочница внешней памяти, графовых вычислений и проверки доказательств вокруг сменных LLM.

```mermaid
flowchart TB
    U[👤 Пользователь / вопрос] --> O[👁️ Observer<br/>суть · цель · карта]
    O --> P[🧭 Planner / router<br/>бюджет · scope · разрешения]
    P --> G[(🕸️ сменный инструмент графа)]
    P --> S[(🗄️ сменный инструмент реестра)]
    G --> E[📦 Пакет доказательств<br/>provenance · trace]
    S --> E
    E --> L[🤖 Сменная LLM]
    L --> V{✅ Verifier}
    V -->|trace подтверждает| A[🗣️ Ответ с доказательством]
    V -->|не хватает| Q[❓ UNKNOWN]
```

Принципы:

- Модель не владеет памятью; памятью, состоянием графа и provenance владеет система.
- Графовые вопросы должны вызывать typed graph operations, а не угадывать пути из текста.
- Retrieval возвращает маленький пакет доказательств, а не весь корпус.
- Подтверждение требует trace. Похожесть не является подтверждением.
- Graphiti, Neo4j, LadybugDB, SQLite и другие базы — сменные инструменты по необходимости; ни одна не является фундаментом или идентичностью Fractal.
- Доказательство в песочнице не является разрешением на production.
