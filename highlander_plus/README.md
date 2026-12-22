# Highlander Plus — проверенные функции с UpCloud · 2026-12-22

Перенесено по слову Велана из серверного Highlander Plus
(`/opt/velantrim/highlander-plus/`) отдельной папкой.
**Только проверенные реально работающие функции. Непроверенное не перенесено.**

## Что внутри

| Папка | Что | Проверка 2026-12-22 |
|---|---|---|
| `mechanisms/` | TombstoneStore, EvidenceLedger, FinalTextGate, confirmed_status | тесты **20/20 OK**, эксперимент: воскрешение 4→0, слияние доказательств 2→0, искажённый текст 5→0, CONFIRMED 6→1 |
| `memory_layers/` | Фрактальная память L0 оригинал / L1 факты / L2 суть / L3 инварианты, поиск по L2, ответ по L0 с provenance, нет опоры — EMPTY | 10 записей Dot+суть, живой запрос ANSWER с provenance `L0/dot1a.txt`, запрос без опоры EMPTY |

Статус: CANDIDATE · HOLD production. Это отдельные модули рядом,
существующий код Fractal Highlander не изменён, к боту не подключено.

## Что НЕ перенесено и почему

- `astra-check/` — AA авто×авто 10/30 FAIL, guard только на шаблоне,
  `enabled=false`, HOLD. Непроверенное — не переносим.
- Личные карточки Велантрийца, портфель, журналы диалогов, `.env`,
  токены, `.bak` — не код, в репозиторий не идут.

## Запуск

```bash
python3 highlander_plus/mechanisms/test_first_package.py
python3 highlander_plus/memory_layers/memory.py "кто должен долг"
python3 highlander_plus/memory_layers/memory.py "квантовый холодильник"  # EMPTY
```
