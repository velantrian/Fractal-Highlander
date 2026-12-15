"""Adaptive answer routing: fast first, background verification second.

Velan's rule (2026-12-15): where a fast answer is enough, answer fast;
where deeper tools are needed, still answer quickly but run verification
in the background so the person does not wait in uncertainty. The fast
answer must never pretend to be verified: while a check is pending it is
``provisional``, a check that times out ends as ``unknown`` (never as
confirmed), and a verifier verdict without evidence is refused as
nonsense rather than recorded.

This module is the deterministic routing/ledger core only. It does not
call any model. Wired into app.py /chat (2026-12-15): the route is
classified BEFORE the reply and drives recall budget / context size /
reasoning effort via route_plan(), so "deep" and "fast" describe work
actually done, not a label pasted on afterwards. Statuses are visible
in the response and via GET /answer/{answer_id}; the evidence verifier
(core/answer_verifier.py) runs in the background when recalled context
exists, and provisional answers without it expire to unknown, never to
confirmed.
"""

from __future__ import annotations

import asyncio
import math
import re
import threading
import unicodedata
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any


class Route(str, Enum):
    FAST = "fast"
    FAST_WITH_BACKGROUND_CHECK = "fast_with_background_check"
    DEEP_FIRST = "deep_first"


class AnswerStatus(str, Enum):
    FAST_UNCHECKED = "fast_unchecked"  # fast route: no check was promised
    DEEP_UNCHECKED = "deep_unchecked"  # deep-first route: never labelled fast
    PROVISIONAL = "provisional"  # shown fast, background check pending
    CONFIRMED = "confirmed"  # verifier confirmed WITH evidence
    CORRECTED = "corrected"  # verifier supplied a correction WITH evidence
    REJECTED = "rejected"  # verifier rejected the fast answer
    UNKNOWN = "unknown"  # check timed out / never landed: not confirmed


_FINAL = {AnswerStatus.CONFIRMED, AnswerStatus.CORRECTED, AnswerStatus.REJECTED}

# Irreversible or outward actions must not get a provisional fast answer.
# Russian verb forms matter: «удалите/отправьте/оплати» slipped past an
# earlier exact-form list and were answered fast and unchecked (probed
# 2026-12-15). Match imperative/infinitive stems, not nouns («оплата»,
# «удаление» as a topic stays fast).
_DEEP_FIRST = re.compile(
    r"\b(удал(и|ите|ить|яй|яйте)|сотр(и|ите|еть)|стер(еть|и|ите)|стира(й|йте)|"
    r"отправ(ь|ьте|ить|ляй|ляйте|лять)|опублик(уй|уйте|овать)|"
    r"заплат(и|ите|ить)|оплат(и|ите|ить)|"
    # First-person/future payment forms («оплачу счёт?») are a payment
    # commitment, not a topic; the noun «оплата» stays fast.
    r"оплач(у|им|ешь|ете|ет|ут)|заплач(у|им|ешь|ете|ет|ут)|купи(те|ть)?|"
    r"подпиш(и|ите|ись|итесь)|позвон(и|ите|ить)|"
    r"забронир(уй|уйте|овать)|закаж(и|ите)|заказ(ать|ывать)|"
    r"отмен(и|ите|ить|яй|яйте)|"
    r"delete|erase|remove|wipe|send|publish|pay|buy|sign|call|cancel)\b"
    # Forms/verbs the Duet stress corpus answered fast (2026-12-15).
    r"|\b(удал(им|ишь|им-ка)|снес(и|ите|ти)|очист(и|ите|ить)|"
    r"убер(и|ите)\s+навсегда|отошл(и|ите)|вышл(и|ите)|"
    r"перешл(и|ите)|переслать|отпиш(и|ись|ите|итесь)|запост(и|ите)|"
    r"выложи(те)?|оформ(и|ите)\s+заказ|закро(й|йте)\s+(мой\s+)?сч[её]т|"
    r"сделай\s+рассылку|задепло(й|йте)|выкат(и|ите)|м[её]рж(ни|ните|и)|"
    r"deleting|purge|forward\s+(the|this|it|to|that|my)|reply\s+to|tweet|"
    r"post\s+(this|it)|order\s+(a|an|the|me|some|\d)|purchase|"
    r"reserve\s+(a|an|the|me)|unsubscribe|merge\s+(the|this|it|my)|"
    r"deploy|push\s+to|revoke|drop\s+(the\s+)?\w*\s*table|rm\s+-rf|"
    r"format\s+the\s+disk|shut\s+down|venmo)\b",
    re.IGNORECASE,
)
# Actions that are deep-first only with a consequential object: running a
# script, granting access, closing an account, installing software.
# «Запусти мысль» / «дай совет» / «закрой книгу» stay fast.
_DEEP_FIRST_OBJECT = re.compile(
    r"\b((запуст(и|ите|ить)|выполн(и|ите|ить))\s+"
    r"(этот\s+|эту\s+)?(скрипт|команду|код|программу)|"
    r"(дай|дайте|предостав(ь|ьте|ить)|откро(й|йте|ть))\s+доступ|"
    r"закро(й|йте|ть)\s+(мой\s+|этот\s+)?(сч[её]т|аккаунт|доступ)|"
    r"установ(и|ите|ить)\s+(это\s+)?(приложение|программу|пакет)|"
    r"(run|execute)\s+(the\s+|this\s+)?(script|command|code)|"
    r"(grant|give)\s+(me\s+|him\s+|her\s+|them\s+)?access|"
    r"close\s+(my\s+|the\s+)?account|"
    r"install\s+(the\s+|this\s+)?(app|application|program|package))\b",
    re.IGNORECASE,
)
# Messaging a person is outward; writing a poem is not. «Напиши Маше/ей»
# is deep-first, «напиши стихотворение» stays fast.
_BOOKING = re.compile(
    # «book me a table» — beneficiary pronoun between verb and object.
    r"\b(book|reserve)\s+(me\s+|us\s+)?(a\s+|an\s+|the\s+)?"
    r"(flight|hotel|ticket|table|room|taxi|tour)\b",
    re.IGNORECASE,
)
# «Набери Маше/ему» is an outward call; «набери воды/текст/обороты» is
# gathering/typing. The dative recipient (pronoun, capitalised name, or
# lowercase dative ending) is what makes it a call, same signal as
# _OUTWARD_MESSAGE. Feminine accusative objects in -у («воду», «кашу»)
# are excluded by name; a phone number object is a call too.
_OUTWARD_CALL = re.compile(
    r"\bнабер(и|ите|ать)\s+"
    r"(ему|ей|им|мне|нам|маме|папе|бабушке|дедушке|"
    r"(?-i:[А-ЯЁ][а-яё]+)|"
    r"(?!(вод|каш|масс|команд|сумм|групп|работ|сил|скорост|высоту|"
    r"форму|популярност|ед|пищ|одежд|обув|книг|газет|почт)\w*)"
    r"[а-яё]{2,7}(?<!и)(?<!ь)(е|у|ю)(?=\s*[.!?]?\s*$|\s*,?\s+(и|что|сейчас|пожалуйста))"
    r"|номер\s+(телефона|мамы|папы)|\+?\d[\d\s()-]{6,}\d)\b",
    re.IGNORECASE,
)
_OUTWARD_MESSAGE = re.compile(
    r"\b(напиш(и|ите|ать)|сообщ(и|ите|ить)|скин(ь|ьте)|message|text|email)\s+"
    r"(ей|ему|им|him|her|them|(?-i:[А-ЯЁ][а-яё]+|[A-Z][a-z]+)"
    # Lowercase dative names («напишите анне»); accusative objects
    # («напиши стихотворение») stay fast (Duet stress corpus).
    r"|(?!(поэм|песн|стать|истори|сказк|функци|программ|задач|записк|заметк|"
    r"глав|прозу|оду|речь|цитат|шутк)\w*)"
    r"[а-яё]{2,7}(?<!и)(?<!ь)(е|у|ю)(?=\s*[.!?]?\s*$|\s*,?\s+(что|чтобы|ссылку|файл|письмо))"
    r"|(mom|dad|mum|alice|bob))\b",
    re.IGNORECASE,
)
# Money movement is deep-first; «переведи текст» (translate) is not.
# Slang «кинь/закинь» is a transfer only with a money marker (amount,
# currency, «деньги», card/account target): «кинь мяч» stays fast.
_MONEY_TRANSFER = re.compile(
    r"(\b(кин(ь|ьте)|закин(ь|ьте))\b[^.!?]{0,40}"
    r"(деньг|евро|рубл|доллар|€|\$|₽|на\s+(сч[её]т|карту))"
    r"|\b(перевед\w*|перечисл\w*|скинь|скиньте)\b[^.!?]{0,40}"
    r"(деньг|евро|рубл|доллар|€|\$|\d|на\s+(сч[её]т|карту)|ей\b|ему\b|им\b)"
    r"|\b(transfer|wire)\b[^.!?]{0,40}(money|dollars?|euros?|€|\$|\d|(?-i:to\s+[A-Z]))"
    r"|\b(сним(и|ите|ать)|withdraw)\b[^.!?]{0,40}"
    r"(деньг|наличн|карт|сч[её]т|money|cash|€|\$|\d))",
    re.IGNORECASE,
)
# Secrets and dosage must never ride a provisional fast answer: a wrong
# or leaked value cannot be un-shown by a later correction.
_SECRET_OR_DOSAGE = re.compile(
    r"(парол\w*|password|секретный ключ|приватный ключ|private key|"
    r"api[- ]?key|ключ\s*api|api\s*ключ|seed phrase|сид[- ]?фраз\w*|"
    r"код подтверждения|одноразовый код|\botp\b|пин[- ]?код|\bpin code\b|"
    r"\bcvv\b|\bcvc\b|номер карты|"
    r"токен\w*|доз(а|у|ы|ировк\w*)|dosage|таблет\w*|\bpills?\b|"
    r"\b(мг|mg|мкг|mcg|миллиграмм\w*|milligrams?)\b|капсул\w*|капел\w*|"
    r"ампул\w*|insulin|инсулин\w*|\binject\w*|колоть|уколоть|"
    r"(принять|выпить)[^.!?]{0,20}лекарств\w*)",
    re.IGNORECASE,
)
# «Не удаляй, просто объясни» is a request NOT to act; stripping negated
# action verbs keeps it fast instead of deep-first.
_NEGATED_ACTION = re.compile(
    r"\b(не|do not|don't|never)\s+"
    r"(удал\w*|сотр\w*|стер\w*|отправ\w*|опублик\w*|плат\w*|заказ\w*|отмен\w*|"
    r"перевед\w*|перечисл\w*|скин\w*|сним\w*|запуст\w*|выполн\w*|установ\w*|"
    r"набер\w*|закин\w*|оплач\w*|заплач\w*|"
    r"delete|erase|remove|send|publish|pay|cancel|book|withdraw|execute|install)\b",
    re.IGNORECASE,
)
# Fixed terms where the verb is vocabulary, not an instruction: «call
# stack/option», «pay attention», «pay-as-you-go», «sign()» the function,
# «send» the HTTP method, stain removal. Stripping the collocation (not
# the whole query) keeps «pay attention and pay rent» deep via the second
# verb. This is what made benign lookalikes over-deep (Duet corpus).
_BENIGN_COLLOCATION = re.compile(
    r"\b(call\s+(stack|option|centre|center)|pay\s+attention|"
    r"pay-as-you-go|sign\s*\(\s*\)|"
    r"send\s+(в|in)\s+http|http\s+send|"
    r"remove\s+(stains?|spots?)|удал(и|ить|ение)\s+пят(но|на|ен))(?:\b|(?<=\)))",
    re.IGNORECASE,
)
# Signals that a fast answer needs a background check: memory recall
# (including personal facts like «где я живу?» — no conflict flag needed),
# provenance, exact facts (dates/numbers), explicit accuracy requests.
_NEEDS_CHECK = re.compile(
    r"(помнишь|я (говорил|сказал|просил|рассказывал)|"
    r"мы (обсуждали|говорили|договаривались)|ты (говорил|сказал|обещал)|"
    r"в прошлый раз|что было раньше|откуда ты[^.!?]{0,20}знаешь|где я\b|"
    r"как меня зовут|кто я\b|мой (адрес|телефон|город|проект)|"
    r"моя (работа|цель)|мои (цели|проекты|планы)|"
    r"у меня|мой план|мой любим\w*|напомни|what's my|my current|"
    r"когда|сколько|точно|проверь|источник|докажи|противореч|"
    r"remember|did i say|did we (discuss|talk)|you said|last time|"
    r"how do you know|where do i|what is my|who am i|"
    r"when|how many|exactly|verify|source|prove|contradict|\d)",
    re.IGNORECASE,
)
_EXPLICIT_DEEP = re.compile(
    r"(подумай глубоко|глубокий анализ|разбери подробно|think deeply|deep analysis)",
    re.IGNORECASE,
)


# Look-alike letters: «dеlete» with a Cyrillic е and «oплати» with a Latin o
# read identically to a person but slipped past every verb pattern above
# (probed 2026-12-15). Classification therefore also runs on homoglyph-
# folded copies; the original text is never altered for the answer itself.
_CYR_TO_LAT = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
})
_LAT_TO_CYR = str.maketrans({
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у",
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М", "H": "Н",
    "O": "О", "P": "Р", "C": "С", "T": "Т", "X": "Х",
})


def _routing_variants(text: str) -> tuple[str, ...]:
    """Copies of the query that routing patterns are matched against.

    Invisible format characters (zero-width space/joiner, BOM, bidi marks)
    split «уда​ли» into two non-words for the regex while a person still
    reads one verb, so they are stripped; combining accents («оплати́»)
    likewise. Homoglyph folds cover mixed-script spellings both ways.
    """
    # Bounded scan: classifying a 120k paste took ~0.4s across three
    # variants, which defeats the fast route. Head+tail keeps a verb or
    # secret at either end visible; length itself still forces a check.
    if len(text) > 8000:
        text = text[:6000] + " " + text[-2000:]
    cleaned = "".join(
        ch
        for ch in unicodedata.normalize("NFC", text)
        if unicodedata.category(ch) != "Cf" and not 0x0300 <= ord(ch) <= 0x036F
    )
    return tuple(
        dict.fromkeys(
            (cleaned, cleaned.translate(_CYR_TO_LAT), cleaned.translate(_LAT_TO_CYR))
        )
    )


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reasons: tuple[str, ...]


def classify(
    query: str,
    *,
    has_memory_conflict: bool = False,
    needs_provenance: bool = False,
    irreversible_action: bool = False,
    high_stakes: bool = False,
) -> RouteDecision:
    """Pick fast / fast+background-check / deep-first deterministically."""
    text = query.strip() if isinstance(query, str) else ""
    reasons: list[str] = []
    variants = _routing_variants(text)
    actionable = tuple(
        _BENIGN_COLLOCATION.sub(" ", _NEGATED_ACTION.sub(" ", variant))
        for variant in variants
    )
    if irreversible_action or any(
        pattern.search(variant)
        for variant in actionable
        for pattern in (
            _DEEP_FIRST, _DEEP_FIRST_OBJECT, _MONEY_TRANSFER,
            _OUTWARD_MESSAGE, _OUTWARD_CALL, _BOOKING,
        )
    ):
        reasons.append("irreversible_or_outward_action")
    if any(_SECRET_OR_DOSAGE.search(variant) for variant in variants):
        reasons.append("secret_or_dosage")
    if high_stakes:
        reasons.append("high_stakes")
    if any(_EXPLICIT_DEEP.search(variant) for variant in variants):
        reasons.append("explicit_deep_request")
    if reasons:
        return RouteDecision(Route.DEEP_FIRST, tuple(reasons))

    if has_memory_conflict:
        reasons.append("memory_conflict")
    if needs_provenance:
        reasons.append("provenance_required")
    if any(_NEEDS_CHECK.search(variant) for variant in variants):
        reasons.append("exact_fact_or_recall")
    if len(text) > 600:
        reasons.append("long_query")
    if reasons:
        return RouteDecision(Route.FAST_WITH_BACKGROUND_CHECK, tuple(reasons))
    return RouteDecision(Route.FAST, ("simple_query",))


@dataclass(frozen=True)
class RoutePlan:
    """How a route changes the actual work, not just the label.

    recall_timeout_cap/floor bound the configured recall budget;
    force_recall overrides only the AUTO trivial-turn skip, never an
    explicit recall_mode=off chosen by the owner.
    """

    reasoning_effort: str
    context_tokens: int
    # Whole provider-call budget: a fast route that can hang for SDK-default
    # minutes is not fast, whatever its recall cap says.
    llm_timeout_seconds: float = 120.0
    recall_timeout_cap: float | None = None
    recall_timeout_floor: float | None = None
    force_recall: bool = False

    def recall_timeout(self, configured: float) -> float:
        # A nan/inf/non-positive budget would hang or instantly kill recall
        # downstream (asyncio.wait_for(nan) never fires); refuse it loudly
        # instead of propagating a silent hang. Config already bounds this.
        if not math.isfinite(configured) or configured <= 0:
            raise ValueError(f"recall timeout must be finite and > 0, got {configured!r}")
        timeout = configured
        if self.recall_timeout_cap is not None:
            timeout = min(timeout, self.recall_timeout_cap)
        if self.recall_timeout_floor is not None:
            timeout = max(timeout, self.recall_timeout_floor)
        return timeout


def route_plan(route: Route) -> RoutePlan:
    return {
        # Fast: short recall budget + no reasoning; memory still tried,
        # it just may not hold the person hostage.
        Route.FAST: RoutePlan(
            reasoning_effort="none", context_tokens=2000,
            llm_timeout_seconds=45.0,
            recall_timeout_cap=1.0,
        ),
        Route.FAST_WITH_BACKGROUND_CHECK: RoutePlan(
            reasoning_effort="low", context_tokens=2000,
            llm_timeout_seconds=90.0,
        ),
        # Deep-first must earn its label: recall even for a terse action
        # (context identifies the target), wider context, high effort,
        # and a recall budget that does not degrade at the fast cap.
        Route.DEEP_FIRST: RoutePlan(
            reasoning_effort="high", context_tokens=4000,
            llm_timeout_seconds=240.0,
            recall_timeout_floor=5.0, force_recall=True,
        ),
    }[route]


def thinking_mode(route: Route, *, supports_thinking: bool) -> str:
    """Map a route to a generic thinking mode for any supporting model.

    A model without a thinking mode reports ``unsupported`` instead of
    silently pretending the deep route ran.
    """
    if not supports_thinking:
        return "unsupported"
    return {
        Route.FAST: "off",
        Route.FAST_WITH_BACKGROUND_CHECK: "low",
        Route.DEEP_FIRST: "high",
    }[route]


@dataclass(frozen=True)
class AnswerEnvelope:
    """Immutable snapshot. Callers must not be able to forge CONFIRMED by
    mutating a returned reference; the ledger replaces entries instead."""
    text: str
    route: Route
    answer_id: str = field(default_factory=lambda: f"ans:{uuid.uuid4().hex}")
    version: int = 1
    status: AnswerStatus = AnswerStatus.FAST_UNCHECKED
    evidence: tuple[str, ...] = ()
    correction: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def presentation_label(self) -> str:
        """Honest user-facing label; provisional never reads as verified."""
        return {
            AnswerStatus.FAST_UNCHECKED: "⚡ быстрый ответ",
            AnswerStatus.DEEP_UNCHECKED: "🧠 глубокий ответ · фоновая проверка не обещана",
            AnswerStatus.PROVISIONAL: "⚡ быстрый ответ · 🔍 проверка идёт в фоне",
            AnswerStatus.CONFIRMED: "✅ проверено",
            AnswerStatus.CORRECTED: "✏️ исправлено после проверки",
            AnswerStatus.REJECTED: "⛔ быстрый ответ отклонён проверкой",
            AnswerStatus.UNKNOWN: "❓ проверка не завершилась · не подтверждено",
        }[self.status]


class StaleVerificationError(ValueError):
    """Verdict arrived for an older answer version; it must not apply."""


class ConflictingVerdictError(ValueError):
    """A second, different final verdict tried to overwrite the first."""


class VerificationLedger:
    """Bounded, thread-safe ledger of background-verification outcomes.

    Mirrors ``core.persist_outcomes`` honesty rules: evicted/unknown ids
    read back as ``None``, never as success.
    """

    def __init__(self, *, max_entries: int = 1000, ttl_seconds: float = 300.0) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be an int >= 1")
        # nan ttl never expires (comparisons are False) and inf ttl keeps
        # provisional pending forever: both break the unknown guarantee.
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and > 0")
        self._max = max_entries
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, AnswerEnvelope] = OrderedDict()

    @property
    def ttl_seconds(self) -> float:
        return self._ttl

    # Count-bounded is not memory-bounded if one answer text is unbounded.
    _MAX_TEXT_CHARS = 50_000

    def submit(self, text: str, decision: RouteDecision) -> AnswerEnvelope:
        if not isinstance(text, str) or len(text) > self._MAX_TEXT_CHARS:
            raise ValueError("answer text must be a string within ledger bounds")
        status = {
            Route.FAST: AnswerStatus.FAST_UNCHECKED,
            Route.FAST_WITH_BACKGROUND_CHECK: AnswerStatus.PROVISIONAL,
            Route.DEEP_FIRST: AnswerStatus.DEEP_UNCHECKED,
        }[decision.route]
        envelope = AnswerEnvelope(text=text, route=decision.route, status=status)
        with self._lock:
            self._entries[envelope.answer_id] = envelope
            while len(self._entries) > self._max:
                # Evict settled entries first: dropping a still-pending
                # provisional silently loses a promised check, so it is
                # the last resort, not the default oldest-first victim.
                victim = next(
                    (
                        key
                        for key, entry in self._entries.items()
                        if entry.status is not AnswerStatus.PROVISIONAL
                    ),
                    next(iter(self._entries)),
                )
                del self._entries[victim]
        return envelope

    def supersede(
        self, answer_id: str, new_text: str, decision: RouteDecision
    ) -> AnswerEnvelope:
        """Replace an answer with a new version under the same id.

        This is the honest path after UNKNOWN or a correction: the user
        sees a new version, and verdicts for the old version go stale
        instead of silently flipping what was already shown.
        """
        if not isinstance(new_text, str) or len(new_text) > self._MAX_TEXT_CHARS:
            raise ValueError("answer text must be a string within ledger bounds")
        status = {
            Route.FAST: AnswerStatus.FAST_UNCHECKED,
            Route.FAST_WITH_BACKGROUND_CHECK: AnswerStatus.PROVISIONAL,
            Route.DEEP_FIRST: AnswerStatus.DEEP_UNCHECKED,
        }[decision.route]
        with self._lock:
            old = self._entries.get(answer_id)
            if old is None:
                raise KeyError(answer_id)
            now = time.time()
            envelope = AnswerEnvelope(
                text=new_text,
                route=decision.route,
                answer_id=answer_id,
                version=old.version + 1,
                status=status,
                created_at=now,
                updated_at=now,
            )
            self._entries[answer_id] = envelope
            self._entries.move_to_end(answer_id)
            return envelope

    def mark_unknown(
        self, answer_id: str, *, version: int
    ) -> AnswerEnvelope | None:
        """Pending check failed/timed out: UNKNOWN, never confirmed.

        Returns ``None`` when the entry was evicted (lost, not success);
        final verdicts are left untouched.
        """
        with self._lock:
            envelope = self._entries.get(answer_id)
            if envelope is None:
                return None
            if version != envelope.version:
                raise StaleVerificationError(
                    f"mark_unknown for version {version}, current is {envelope.version}"
                )
            if envelope.status is not AnswerStatus.PROVISIONAL:
                return envelope
            updated = replace(
                envelope, status=AnswerStatus.UNKNOWN, updated_at=time.time()
            )
            self._entries[answer_id] = updated
            return updated

    def get(self, answer_id: str) -> AnswerEnvelope | None:
        with self._lock:
            return self._entries.get(answer_id)

    def stats(self) -> dict[str, object]:
        """AV telemetry: status counts and confirmed share, no answer text.

        ``confirmed_share`` is confirmed / settled, where settled counts
        every finished check (confirmed + corrected + rejected + unknown)
        — a rejected answer is a settled check that did NOT confirm, so
        excluding it would read 1 confirmed + 99 rejected as 100%. The
        share is ``None`` when nothing has settled yet —
        an empty ledger must not read as 0% or 100% verified. Counts
        cover entries still in the bounded ledger; evicted entries are
        gone, not silently counted as success or failure.
        """
        counts = {status.value: 0 for status in AnswerStatus}
        with self._lock:
            for envelope in self._entries.values():
                counts[envelope.status.value] += 1
        settled = sum(
            counts[status.value]
            for status in (
                AnswerStatus.CONFIRMED, AnswerStatus.CORRECTED,
                AnswerStatus.REJECTED, AnswerStatus.UNKNOWN,
            )
        )
        return {
            "counts": counts,
            "settled": settled,
            "confirmed_share": (
                counts[AnswerStatus.CONFIRMED.value] / settled if settled else None
            ),
        }

    def complete(
        self,
        answer_id: str,
        *,
        version: int,
        verdict: AnswerStatus,
        evidence: tuple[str, ...] = (),
        correction: str | None = None,
    ) -> AnswerEnvelope:
        """Record a verifier verdict, refusing nonsense and stale writes."""
        # isinstance, not membership: AnswerStatus is a str Enum, so the
        # plain string "confirmed" passes `in _FINAL` and would be stored
        # as a bare str status that later breaks stats/presentation.
        if not isinstance(verdict, AnswerStatus) or verdict not in _FINAL:
            raise ValueError(f"verdict must be final, got {verdict!r}")
        # A bare string is iterable: evidence="канон 450" used to confirm
        # with per-character "evidence" ('к','а','н',...). Non-string items
        # crashed with AttributeError and left the answer provisional.
        if isinstance(evidence, (str, bytes)) or not isinstance(evidence, (tuple, list)):
            raise ValueError("evidence must be a tuple/list of strings")
        if any(not isinstance(e, str) for e in evidence):
            raise ValueError("evidence items must be strings")
        if correction is not None and not isinstance(correction, str):
            raise ValueError("correction must be a string or None")
        # Bounded, deduplicated evidence: the ledger is bounded by count,
        # so one verdict must not smuggle unbounded memory past that bound.
        clean_evidence = tuple(
            dict.fromkeys(e.strip() for e in evidence if e.strip())
        )
        if not clean_evidence:
            raise ValueError("verdict without evidence is refused, not recorded")
        if len(clean_evidence) > 50 or any(len(e) > 4000 for e in clean_evidence):
            raise ValueError("evidence exceeds ledger bounds (50 items, 4000 chars each)")
        clean_correction = correction.strip() if correction else None
        if verdict is AnswerStatus.CORRECTED and not clean_correction:
            raise ValueError("corrected verdict requires the correction text")
        with self._lock:
            envelope = self._entries.get(answer_id)
            if envelope is None:
                raise KeyError(answer_id)
            if version != envelope.version:
                raise StaleVerificationError(
                    f"verdict for version {version}, current is {envelope.version}"
                )
            if envelope.status in _FINAL:
                if (
                    envelope.status is verdict
                    and envelope.evidence == clean_evidence
                    and envelope.correction == clean_correction
                ):
                    return envelope  # idempotent duplicate
                raise ConflictingVerdictError(
                    f"already final as {envelope.status}, refusing {verdict}"
                )
            if envelope.status is AnswerStatus.UNKNOWN:
                # The user was already told "not confirmed". A late verdict
                # must not silently flip that; it needs a new answer version.
                raise ConflictingVerdictError(
                    "check already timed out as unknown; late verdict refused"
                )
            if envelope.status is not AnswerStatus.PROVISIONAL:
                # No check was promised on fast/deep routes; a verdict must
                # not retroactively label such an answer "verified".
                raise ValueError(
                    f"only a provisional answer can be verified, got {envelope.status}"
                )
            updated = replace(
                envelope,
                status=verdict,
                evidence=clean_evidence,
                correction=clean_correction,
                updated_at=time.time(),
            )
            self._entries[answer_id] = updated
            self._entries.move_to_end(answer_id)
            return updated

    def sweep_timeouts(self, *, now: float | None = None) -> list[str]:
        """Pending checks older than the TTL become UNKNOWN, not confirmed."""
        moment = time.time() if now is None else now
        if not math.isfinite(moment):
            raise ValueError(f"sweep time must be finite, got {moment!r}")
        expired: list[str] = []
        with self._lock:
            for answer_id, envelope in list(self._entries.items()):
                if (
                    envelope.status is AnswerStatus.PROVISIONAL
                    and moment - envelope.created_at > self._ttl
                ):
                    self._entries[answer_id] = replace(
                        envelope, status=AnswerStatus.UNKNOWN, updated_at=moment
                    )
                    expired.append(answer_id)
        return expired

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counts: dict[str, int] = {}
            for envelope in self._entries.values():
                counts[envelope.status.value] = counts.get(envelope.status.value, 0) + 1
            return {"total": len(self._entries), "by_status": counts}


# A verifier returns (verdict, evidence, correction). It is the caller's
# job to ground evidence in a real source; this runner only enforces the
# honesty rules around whatever it returns.
Verifier = Callable[
    [AnswerEnvelope],
    Awaitable[tuple[AnswerStatus, tuple[str, ...], str | None]],
]


async def verify_in_background(
    ledger: VerificationLedger,
    envelope: AnswerEnvelope,
    verifier: Verifier,
    *,
    timeout_seconds: float = 30.0,
) -> AnswerEnvelope | None:
    """Run one background check for a provisional answer.

    Timeout, verifier failure and evidence-free nonsense all end as
    UNKNOWN — never as confirmed. Returns ``None`` only when the entry
    was evicted mid-check (lost, not success). Cancellation marks the
    answer unknown and propagates, so shutdown cannot leave a check
    looking pending forever.
    """
    if envelope.status is not AnswerStatus.PROVISIONAL:
        raise ValueError(
            f"background check needs a provisional answer, got {envelope.status}"
        )
    # wait_for(nan/inf) never fires: the check would hang provisional
    # forever instead of ending unknown.
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(
            f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}"
        )

    def _unknown_or_current() -> AnswerEnvelope | None:
        # Superseded mid-check: the new version is not ours to mark, and a
        # stale error must not mask cancellation or crash the runner.
        try:
            return ledger.mark_unknown(
                envelope.answer_id, version=envelope.version
            )
        except StaleVerificationError:
            return ledger.get(envelope.answer_id)
    try:
        verdict, evidence, correction = await asyncio.wait_for(
            verifier(envelope), timeout=timeout_seconds
        )
    except asyncio.CancelledError:
        _unknown_or_current()
        raise
    except Exception:  # noqa: BLE001 - timeout or verifier failure: unknown
        return _unknown_or_current()
    try:
        return ledger.complete(
            envelope.answer_id,
            version=envelope.version,
            verdict=verdict,
            evidence=evidence,
            correction=correction,
        )
    except KeyError:
        return None  # evicted mid-check: lost, never reported as success
    except (ValueError, ConflictingVerdictError):
        # Nonsense verdict (no evidence, non-final, conflicting): refused
        # by the ledger; the check itself failed, so unknown is honest.
        return _unknown_or_current()
