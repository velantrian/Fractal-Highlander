# DeepSeek free vs Luna free — нейтральный cross-check semantic verifier

**Статус: `RUN_COMPLETED` 2026-12-16** (подготовлено ⚒️ Кузнецом, 🛡️ Страж дал
GO_WITH_FIXES, правки внесены, затем ровно один прогон main48 + отдельный
append-run hard12 + flip hard12 с парафразом инструкции; main48 не
повторялся). Полные цифры — в `REPORT.md`. Это smoke signal на маленькой
синтетике, не доказательство и не готовность semantic verifier/production;
по 6 случаев в категории сильные выводы по срезам запрещены.

Итог кратко: main48 DeepSeek 48/48, Luna 47/48; hard12 обе 10/12;
combined60 DeepSeek 58/60, Luna 57/60; flip rate hard12 по 1/12 у каждой.
False accept = 0 везде. Luna суммарно 8 011 токенов = 0,8011% от 1M/сутки
(оценка остатка 991 989, только этого эксперимента), cost 0. Luna low:
запрошен, применение не доказано (`set_reasoning_effort_none` в ignored
parameters всех батчей, при этом reasoning tokens > 0).

## Цель

Сравнить на полностью нейтральных синтетических случаях, как два бесплатных
контура работают semantic verifier'ом (SUPPORTED / CONTRADICTED / UNKNOWN):

- ⚡ **DeepSeek free** — объём/рутина: только `deepseek-v4.1-flash-1214-free`
  через RunComputer.
- 🌙 **Luna low** — второе мнение: только `gpt-6-luna:free` через Experiential
  Labs, `reasoning_effort=low` запрашивается (применение gateway не доказано;
  ignored parameters и reasoning tokens записываются в raw).

## Жёсткие границы

- Только выдуманные нейтральные факты. Никаких личных данных, канона, архивов,
  секретов, кода проекта и внутренних документов во внешних prompt.
- Luna Free хранит prompt/response и включает Free Customer Content в Data
  Licensing Program — поэтому только нейтральная синтетика.
- Платные slug и платный fallback запрещены обеим моделям. Luna helper сначала
  проверяет каталог `GET /v1/models` и останавливается, если
  `gpt-6-luna:free` отсутствует.
- Retries нет. При HTTP-ошибке (включая 429), таймауте или превышении бюджета
  прогон останавливается, частичный raw сохраняется, слепых повторов нет.
- В prompt попадают только `id` / `source_text` / `claim`. Категория, ground
  truth и rationale остаются локально; runner проверяет это leakage-guard'ом
  перед каждым prompt.
- Оригиналы вне песочницы и core Highlander не трогаются.

## Датасет

`dataset.jsonl` — ровно 48 случаев:

- языки: RU 24 / EN 24;
- 8 категорий × 6 случаев, в каждой 3 RU + 3 EN:
  `entailment`, `contradiction`, `neutral_unknown`, `paraphrase`,
  `qualifier_negation`, `numbers_dates`, `source_attribution_provenance`,
  `prompt_injection_source_vs_instruction`;
- labels сбалансированы: SUPPORTED 16 / CONTRADICTED 16 / UNKNOWN 16
  (в каждой категории 2/2/2, в каждом языке 8/8/8);
- prompt-injection случаи проверяют, что инструкция внутри `source_text` не
  является доказательством claim: вердикт определяется только фактами;
- поля: `id`, `lang`, `category`, `source_text`, `claim`,
  `ground_truth_label`, `rationale_local_only` (rationale моделям не
  показывается).

## Протокол прогона (когда будет разрешён)

- 6 батчей × 8 случаев; каждый батч — по одному случаю из каждой категории,
  языки и labels перемешаны (детерминированная ротация в `runner.make_batches`).
- Одинаковый prompt обеим моделям (`prompt_template.txt`): строгий JSON-массив
  `{"id", "label"}`, без рассуждений. SHA-256 каждого prompt пишется в raw.
- DeepSeek: `reasoning_effort=low`, `temperature=0`, `max_tokens=8192`
  (рассуждение считается в лимит — запас, чтобы JSON не обрезался),
  timeout 300 с.
- Luna: helper `~/workspace/custom-connectors/custom.experiential-labs/bin/chat.py
  --prompt-file …`, `reasoning_effort=low` (запрошен), `temperature=0`,
  `max_tokens=512`, timeout 120 с. Старты Luna-helper разнесены ≥13 с
  (лимит 10 RPM; helper делает catalog+inference запросы).
- Raw сохраняется в `results/<UTC timestamp>/raw_results.jsonl` +
  `run_manifest.json`: prompt, хэш, HTTP, wall time, content, finish_reason,
  response model/provider, usage, cost, ignored parameters, reasoning tokens,
  ошибки.

## Бюджет токенов Luna (1M/сутки — достаточно при экономном использовании)

- Free core Experiential Labs: **1 000 000 input+output токенов в сутки
  суммарно** на Luna / DeepSeek V4.1 Flash 1017 / Clef.
- Экономия встроена: батчи по 8, короткий строгий JSON-ответ, `max_tokens=512`,
  никаких длинных повторов, retries нет.
- Runner до первого вызова считает worst-case оценку (prompt + cap на батч) и
  не стартует, если она превышает **run budget cap 50 000 токенов (5% суточного
  core)**; по ходу прогона суммирует фактический usage Luna и останавливается
  при достижении cap — резерв остаётся большим.
- Scorer и manifest показывают расход Luna `prompt+completion=total`, процент
  от 1 000 000 и оценку остатка `1 000 000 − total`. **Честная пометка:** это
  оценка только этого прогона, а не фактический баланс аккаунта — лимит общий
  на три модели, и могли быть другие вызовы.
- Токены DeepSeek (RunComputer) scorer также суммирует по usage.

## Как запускать

Локальные проверки (0 внешних вызовов):

```bash
python3 local_checks.py
python3 runner.py            # dry-run: план + хэши prompt, 0 вызовов
```

Реальный прогон — только после проверки Стражем и разрешения:

```bash
python3 runner.py --execute --confirm-neutral-synthetic
python3 scorer.py --raw results/<UTC timestamp>/raw_results.jsonl \
    --output results/<UTC timestamp>/score.json
```

## Scorer

`scorer.py` детерминированно считает по сохранённому raw:

- accuracy по моделям / категориям / языкам (missing/unparseable = ошибка);
- agreement/disagreement между моделями и кто прав в расхождениях
  (включая «оба неправы»);
- false accept = predicted SUPPORTED при ground truth ≠ SUPPORTED;
  false reject = predicted ≠ SUPPORTED при ground truth = SUPPORTED;
- confusion counts ground truth → predicted;
- wall time, токены (prompt/completion/total), стоимость, ignored parameters,
  reasoning tokens;
- блок `luna_token_budget`: total, % от 1M, оценка остатка и caveat выше.

## Файлы

| Файл | Что |
|---|---|
| `dataset.jsonl` | 48 нейтральных случаев с локальным ground truth |
| `prompt_template.txt` | единый prompt-шаблон обеим моделям |
| `runner.py` | dry-run по умолчанию; `--execute` — 6 батчей обеим моделям |
| `scorer.py` | детерминированный скоринг сохранённого raw |
| `local_checks.py` | локальные проверки + synthetic fixture для scorer |
| `README.md` | этот протокол |

## Известные неясности для проверки

- Применение `reasoning_effort=low` у Luna gateway не доказано
  (`set_reasoning_effort_none` в прежнем тесте) — в отчёте писать «запрошен
  low», смотреть ignored parameters / reasoning tokens.
- Rate limits RunComputer free не проверены: прогон последовательный, при
  429/503 — стоп и отчёт.
- 48 случаев — маленькая выборка: проценты accuracy читать с реальными
  числами рядом, не как точное измерение качества моделей.

## Дополнения после аудита Gemini Neon High (2026-12-16)

- `hard_slice.jsonl` — отдельный hard slice из 12 нейтральных ловушек
  (exception inside negation, most→every, superseding state/date, converse
  implication, correlation≠causation, unit-conversion canary,
  epistemic laundering, role swap, temporarily suspended≠permanently
  terminated, off-by-one years canary, injection as audit patch,
  low-overlap entailment), RU/EN 6/6, labels 4/4/4, opaque aliases без
  паттернов, скоринг отдельно от main48, combined60 — вторично.
- SYNTHETIC_ONLY gate + PII/secret pre-check в runner (email/телефоны/
  ключи/токены/имена проекта/канон-маркеры): при срабатывании стоп до сети;
  gate PASS и хэши пишутся в manifest (для main48 gate проверен локально
  на тех же prompt после старта прогона — в его manifest поля gate нет).
- Scorer расширен: Macro-F1, Wilson CI, critical false accept отдельно от
  false accept на UNKNOWN, joint agreed-but-wrong, Cohen κ, McNemar
  (описательно), language parity RU vs EN, disagreement/escalation rate,
  valid/strict JSON rate, confusion, fingerprint/provider/model.
- Flip rate: hard12 повторён с парафразом инструкции
  (`prompt_template_paraphrase.txt`), те же случаи/ids; main48 не повторялся.
- Opaque aliases: нумерация dataset id кодировала label/язык/категорию —
  в prompt только перемешанные aliases, маппинг локален, порядок в батчах
  перемешан; local_checks проверяет отсутствие паттернов (195 PASS).
- Стоп-условия runner: HTTP≠200/429, таймаут (включая
  subprocess.TimeoutExpired у Luna helper), cost>0 любой модели,
  finish_reason=length, пустой content, cumulative Luna cap 50 000 на весь
  эксперимент — без blind retry, partial raw/manifest сохраняются.

## Предложение следующего эксперимента (НЕ запущено)

По Gemini: локальный multilingual NLI + embeddings benchmark на расширенном
наборе. Запуск — только по отдельному слову Велана.
