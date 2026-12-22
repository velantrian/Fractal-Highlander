"""Первый пакет Астры 6.3 — референсные механизмы ТОЛЬКО для песочницы.

Статус: SANDBOX · CANDIDATE · NOT_PRODUCTION.
Это не код основного Highlander Plus/Crystal и не доказательство готовности:
минимальные модели четырёх правил, чтобы измерить было→стало тестами.
Перенос в основной проект — только при VERIFIED_100 и слове Велана.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- tombstone
class TombstoneStore:
    """Запрет удалённого источника, переживающий перезапуск (файл на диске).

    Правило Астры №1: tombstone после restart; отвергнутое не воскресает
    повторной экстракцией того же source_id или того же содержимого (hash).
    Известный предел модели: парафраз с новым текстом hash не поймает —
    это отдельная задача (см. ERRORS-CHANGES.md), не заявляем обратное.
    """

    def __init__(self, path: str):
        self.path = path
        self._data = {"sources": {}, "tombstones": {}, "derived": {}}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                self._data = json.load(fh)

    def _save(self) -> None:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, ensure_ascii=False, sort_keys=True)
        os.replace(tmp, self.path)  # атомарная замена: restart не видит полуфайл

    def add_source(self, source_id: str, content: str) -> bool:
        """False = отклонено tombstone'ом (по id или по hash содержимого)."""
        digest = _sha(content)
        if source_id in self._data["tombstones"]:
            return False
        if any(t["content_sha256"] == digest
               for t in self._data["tombstones"].values()):
            return False
        self._data["sources"][source_id] = {"content_sha256": digest}
        self._save()
        return True

    def add_derived(self, claim_id: str, source_id: str) -> bool:
        if source_id in self._data["tombstones"]:
            return False
        self._data["derived"][claim_id] = {"source_id": source_id, "valid": True}
        self._save()
        return True

    def tombstone(self, source_id: str, reason: str) -> int:
        """Удаляет источник, ставит запрет, отзывает производные claims.

        Возвращает число отозванных производных claims.
        """
        src = self._data["sources"].pop(source_id, None)
        digest = src["content_sha256"] if src else None
        self._data["tombstones"][source_id] = {
            "reason": reason, "content_sha256": digest}
        revoked = 0
        for claim in self._data["derived"].values():
            if claim["source_id"] == source_id and claim["valid"]:
                claim["valid"] = False
                revoked += 1
        self._save()
        return revoked

    def is_blocked(self, source_id: str) -> bool:
        return source_id in self._data["tombstones"]

    def derived_valid(self, claim_id: str) -> bool:
        claim = self._data["derived"].get(claim_id)
        return bool(claim and claim["valid"])


# ------------------------------------------------------- evidence, не сливать
class MergeConflict(Exception):
    """Один evidence_id пытаются отдать доказательству другого источника."""


class EvidenceLedger:
    """Правило Астры №2: доказательства разных источников не объединять
    под одним ID. Ключ записи — (source_id, span_sha256); внешний id,
    уже занятый другим источником/span, отклоняется, а не перезаписывается.
    """

    def __init__(self):
        self._by_id: dict[str, dict] = {}
        self._by_key: dict[tuple[str, str], str] = {}

    def add(self, evidence_id: str, source_id: str, span: str,
            locator: str) -> str:
        key = (source_id, _sha(span))
        existing = self._by_id.get(evidence_id)
        if existing is not None:
            if (existing["source_id"], existing["span_sha256"]) != key:
                raise MergeConflict(
                    f"{evidence_id}: занят источником "
                    f"{existing['source_id']}, нельзя слить с {source_id}")
            return evidence_id  # идемпотентный повтор того же доказательства
        if key in self._by_key:
            return self._by_key[key]  # то же доказательство — тот же id
        self._by_id[evidence_id] = {
            "source_id": source_id, "span": span,
            "span_sha256": key[1], "locator": locator}
        self._by_key[key] = evidence_id
        return evidence_id

    def get(self, evidence_id: str) -> dict | None:
        return self._by_id.get(evidence_id)

    def __len__(self) -> int:
        return len(self._by_id)


# ------------------------------------------------------- проверка финального текста
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_ENTITY = re.compile(r"(?<![\w])[A-ZА-ЯЁ][a-zа-яё]{2,}")
_NEGATIONS = {"не", "нет", "никогда", "no", "not", "never"}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUM.findall(text)}


def _entities(text: str) -> set[str]:
    # первое слово предложения не считаем сущностью (заглавная по позиции)
    words = text.split()
    body = " ".join(words[1:]) if words else ""
    return set(_ENTITY.findall(body))


def _negated(text: str) -> bool:
    return bool(_NEGATIONS & set(re.findall(r"[a-zа-яё]+", text.lower())))


class FinalTextGate:
    """Правило Астры №3: проверять финальный текст голоса, а не только план.

    Детерминированный минимум, НЕ NLI: финальный текст не вправе вводить
    числа/сущности, которых нет в одобренных claims, и не вправе менять
    полярность (отрицание) одобренного утверждения.
    """

    def check(self, final_text: str, approved_claims: list[str]) -> dict:
        approved = " ".join(approved_claims)
        extra_numbers = _numbers(final_text) - _numbers(approved)
        extra_entities = _entities(final_text) - _entities(approved)
        polarity_flip = _negated(final_text) != _negated(approved)
        problems = []
        if extra_numbers:
            problems.append(f"новые числа: {sorted(extra_numbers)}")
        if extra_entities:
            problems.append(f"новые сущности: {sorted(extra_entities)}")
        if polarity_flip:
            problems.append("полярность изменена (отрицание)")
        return {"ok": not problems, "problems": problems}


# ------------------------------------------------------- эталоны CONFIRMED
def confirmed_status(case: dict) -> str:
    """Правило Астры №4: эталон CONFIRMED.

    CONFIRMED только при всех условиях: атомарный claim, дословный span,
    точный локатор, независимая перепроверка. Иначе честно ниже.
    """
    if case.get("contradicted"):
        return "CONFLICT"
    if not case.get("atomic_claim"):
        return "PARTIAL"
    if not case.get("verbatim_span"):
        return "PARTIAL"
    if not case.get("exact_locator"):
        return "PARTIAL"
    if not case.get("independent_recheck"):
        return "PARTIAL"
    return "CONFIRMED"
