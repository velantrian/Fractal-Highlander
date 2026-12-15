# 🧭 Architecture / Архитектура

🇬🇧 English · 🇷🇺 Русский

## 🇬🇧 English

Fractal Highlander is a sandbox for external memory, graph computation and evidence checking around replaceable LLMs.

```mermaid
flowchart TB
    U[👤 User / question] --> O[👁️ Observer<br/>essence · goal · map]
    O --> P[🧭 Planner / router<br/>budget · scope · permissions]
    P --> G[(🕸️ LadybugDB graph)]
    P --> S[(🗄️ SQLite registry)]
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
- Neo4j is optional research history, not a required runtime dependency.
- Sandbox evidence is not production authorization.

## 🇷🇺 Русский

Fractal Highlander — песочница внешней памяти, графовых вычислений и проверки доказательств вокруг сменных LLM.

```mermaid
flowchart TB
    U[👤 Пользователь / вопрос] --> O[👁️ Observer<br/>суть · цель · карта]
    O --> P[🧭 Planner / router<br/>бюджет · scope · разрешения]
    P --> G[(🕸️ граф LadybugDB)]
    P --> S[(🗄️ реестр SQLite)]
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
- Neo4j — необязательная история исследования, а не обязательная runtime-зависимость.
- Доказательство в песочнице не является разрешением на production.
