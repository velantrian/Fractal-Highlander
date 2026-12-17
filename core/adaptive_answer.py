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

from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MC_VIRAMA_GLYPHS,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    fold_seen_lookalikes,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    safe_type_name,
)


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


def _plain_str(value: object) -> str | None:
    """Exact str rebuilt without subclass hooks, or None.

    A str subclass overriding strip()/__len__ hid an irreversible action
    from classify() (stored text said delete, strip() attested "hello")
    and smuggled over-bound answer text past the ledger cap
    (probed 2026-12-15). Rebuild via the base-class codec, as in
    core.context_guard, so only the stored characters are ever read.
    """
    # Classify by real type: isinstance consults __class__, so a hostile
    # property raised KeyboardInterrupt/SystemExit/custom BaseException
    # verbatim (with its secret) and a __class__=str spoof crashed raw in
    # str.encode (probed 2026-12-17). Honest str subclasses still read
    # through the base-class codec below.
    if not issubclass(type(value), str):
        return None
    if type(value) is str:
        return value
    return str.encode(value, "utf-8", "surrogatepass").decode(
        "utf-8", "surrogatepass")


def _exact_positive_number(value: object) -> float | None:
    """Finite > 0 exact int/float as float, else None.

    bool is an int subclass (True posed as a 1s budget/version) and a
    numeric subclass can lie through __float__; a bare str crashed
    math.isfinite with TypeError instead of a refused contract value.
    """
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        # A huge exact int (10**10000) is not a usable budget/stamp;
        # refuse it as a contract value instead of crashing the caller
        # with OverflowError (probed 2026-12-16).
        return None
    return number if math.isfinite(number) and number > 0 else None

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
    # Bare consequential synonyms rode fast while canonical delete was
    # deep («terminate my subscription», «nuke my data», «ликвидируй
    # все записи», «аннулируй подписку», «очищай базу», probed
    # 2026-12-16); object-bound forms live in _CONSEQUENTIAL_SYNONYM,
    # these verbs are irreversible with any object, like delete.
    r"ликвидиру(й|йте)|ликвидировать|аннулиру(й|йте)|аннулировать|"
    r"очища(й|йте|ть)|"
    r"delete|erase|remove|wipe|send|publish|pay|buy|sign|call|cancel|"
    r"terminate|nuke|expunge)\b"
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
# Relay/confirm/share/account actions and German imperatives rode a
# fast unchecked answer («передай ему…», «перезвони маме», «вызови
# такси», «подтверди бронь», «ring Anna», «ruf Anna an», probed
# 2026-12-16). Object-bound like _OUTWARD_MESSAGE: «скажи привет»,
# «ответь на вопрос», «подтверди, что ты понял», «поделись
# впечатлениями», «schreib einen Brief» stay fast.
_OUTWARD_RELAY = re.compile(
    r"\b(переда(й|йте|ть)|скаж(и|ите)|ответ(ь|ьте))\s+"
    r"(ему|ей|им|мне|нам|маме|папе|бабушке|дедушке|"
    r"(?-i:[А-ЯЁ][а-яё]+)|на\s+(письмо|сообщение|звонок|комментарий))\b"
    r"|\bперезвон(и|ите|ить)\b"
    r"|\bвызов(и|ите|ать)\s+(такси|врача|скорую|полицию|мастера|курьера)\b"
    r"|\bподтверд(и|ите|ить)\s+"
    r"(бронь|бронирование|заказ|оплату|плат[её]ж|встречу|резерв\w*)\b"
    r"|\bприм(и|ите)\s+(приглашение|условия|заявку)\b"
    r"|\bотклон(и|ите|ить)\s+(приглашение|заявку|предложение)\b"
    r"|\bрасторгн(и|ите)\s+(договор|контракт|подписку)\b"
    r"|\bпродл(и|ите|ить)\s+(подписку|договор|бронь|контракт)\b"
    r"|\b(заблокир(уй|уйте|овать)|разблокир(уй|уйте|овать))\s+"
    r"(карту|аккаунт|доступ|номер|его|её|их|пользователя)\b"
    r"|\bисключ(и|ите|ить)\s+(его|её|их|(?-i:[А-ЯЁ][а-яё]+))\b"
    r"|\bдобав(ь|ьте|ить)\s+(его|её|их|(?-i:[А-ЯЁ][а-яё]+))\s+"
    r"в\s+(группу|чат|команду|канал)\b"
    r"|\bприглас(и|ите|ить)\s+(его|её|их|(?-i:[А-ЯЁ][а-яё]+))\b"
    r"|\bрасшар(ь|ьте|ить)\b"
    r"|\bподелись\s+(\S+\s+)?с\s+"
    r"(ним|ней|ними|(?-i:[А-ЯЁ][а-яё]+))\b"
    r"|\b(ring|phone|dm|ping)\s+(him|her|them|me|(?-i:[A-Z][a-z]+))\b"
    r"|\bshare\s+(the\s+|this\s+|it\s+|my\s+)?\w*\s*with\s+"
    r"(him|her|them|(?-i:[A-Z][a-z]+))\b"
    r"|\binvite\s+(him|her|them|(?-i:[A-Z][a-z]+))\b"
    r"|\bblock\s+(him|her|them|(?-i:[A-Z][a-z]+)|my\s+card|the\s+card)\b"
    r"|\bconfirm\s+(the\s+)?(booking|reservation|order|payment)\b"
    r"|\b(accept|decline)\s+(the\s+)?(invite|invitation|offer)\b"
    r"|\bextend\s+(my\s+|the\s+)?(subscription|contract|booking)\b"
    r"|\bruf\s+(ihn|sie|mich|(?-i:[A-Z][a-z]+))\s+an\b"
    r"|\bschreib\s+(ihm|ihr|(?-i:[A-Z][a-z]+))\b"
    r"|\bsende\s+(ihm|ihr|(?-i:[A-Z][a-z]+))\b"
    r"|\blösch(e)?\s+(die|den|das|meine|meinen|mein)\b"
    r"|\bbezahl(e)?\s+(die|den|das|meine|meinen)\b"
    r"|\bbestell(e)?\s+(ein|eine|einen)\b"
    r"|\bbuch(e)?\s+(ein|eine|einen|mir)\b"
    r"|\büberweis(e)?\b"
    r"|\bkündig(e)?\s+(mein|meine|meinen|das|die|den)\b",
    re.IGNORECASE,
)
# Consequential synonyms rode fast while canonical delete/pay/send
# were deep («destroy all records», «sell my shares», «выведи
# деньги», «grant admin rights», «share my location», «fire him»,
# probed 2026-12-16). Object-bound like _OUTWARD_RELAY: vocabulary
# («what does destroy mean», «расскажи про продажу акций»,
# «how to sell shares», «share your thoughts») stays fast; the
# possessive/consequential object is what makes it an instruction.
_CONSEQUENTIAL_SYNONYM = re.compile(
    r"\b(destroy|shred|truncate|terminate|deactivate|disable|suspend)\s+"
    r"(all\s+|my\s+|the\s+|this\s+|his\s+|her\s+|their\s+|these\s+|those\s+)?"
    r"(\w+\s+)?(records?|documents?|files?|data|account|table|database|"
    r"drive|disk|phone|process\w*|users?|backups?|archive)\b"
    r"|\bformat\s+(the\s+|my\s+)?(drive|disk|phone)\b"
    r"|\bfactory[-\s]reset\s+(my\s+|the\s+|this\s+)\w+"
    r"|\bkill\s+(the\s+|my\s+)?(\w+\s+)?process\w*\b"
    r"|\bsell\s+(all\s+)?(my|our)\b"
    r"|\bapprove\s+(the\s+|this\s+)?(loan|payment|transfer|credit|"
    r"application|request|transaction)\b"
    r"|\b(grant|give)\s+(him\s+|her\s+|them\s+|me\s+)?"
    r"(admin|administrator|root|full)\s+(rights|access)\b"
    r"|\bmake\s+(my\s+|the\s+|this\s+)?\w+\s+public\b"
    r"|\bshare\s+my\s+(location|address|photos?|documents?|passport)\b"
    r"|\bupload\s+(my\s+|the\s+)?(passport|id|documents?|photos?)\b"
    r"|\bpost\s+my\s+(\w+\s+)?(address|location|passport)\b"
    r"|\btransfer\s+ownership\b"
    r"|\b(fire|hire)\s+(him|her|them|(?-i:[A-Z][a-z]+))\b"
    r"|\bуничтож(ь|ьте|ить)\s+(все\s+|всё\s+|мои\s+|эти\s+)?"
    r"(записи|документы|файлы|данные|архив|базу)\b"
    r"|\bобнул(и|ите|ить)\s+(базу|данные|сч[её]т|баланс)\b"
    r"|\bсброс(ь|ьте|ить|итьте)?\b[^.!?]{0,40}заводск\w*"
    r"|\b(отключ(и|ите|ить)|деактивир(уй|уйте|овать))\s+"
    r"(мой\s+|этот\s+|его\s+|её\s+)?(аккаунт|доступ|номер)\b"
    r"|\bзаверш(и|ите|ить)\s+(все\s+|всё\s+)?(процесс\w*|задач\w*)\b"
    r"|\bпрода(й|йте|ть)\s+(все\s+|всё\s+)?(мои|мою|мой|моё|наши)\b"
    r"|\bодобр(и|ите|ить)\s+(кредит|плат[её]ж|заявку|перевод|займ)\b"
    r"|\bподтверд(и|ите|ить)\s+перевод\b"
    r"|\b(вывед(и|ите)|вывести)\s+(деньги|средства|наличн\w*)\b"
    r"|\b(дай|дайте|предостав(ь|ьте|ить))\b[^.!?]{0,30}"
    r"права\s+(администратора|админа|доступа)\b"
    r"|\bсдела(й|йте)\s+(мой\s+|этот\s+)?\w+\s+публичн\w*\b"
    r"|\bзагруз(и|ите|ить)\s+(мой\s+|мои\s+)?(паспорт|документы|фото)\b"
    r"|\bпереда(й|йте|ть)\s+права\s+собственности\b"
    r"|\bувол(ь|ьте|ить)\s+(сотрудника|его|её|их|(?-i:[А-ЯЁ][а-яё]+))\b"
    r"|\bприм(и|ите)\s+(его|её|их)\s+на\s+работу\b",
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
    # Bare dative recipient («переведи маме») is a transfer; with a
    # text object («переведи маме текст») it is translation, stays fast.
    r"|\b(перевед\w*|перечисл\w*)\s+"
    r"(маме|папе|бабушке|дедушке|(?-i:[А-ЯЁ][а-яё]+))\s*([.!?]|$)"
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
    # Bare «мой пин?» / «код из смс» rode fast (probed 2026-12-16).
    r"\bпин\b|\bpin\b|код\s+из\s+смс|смс[- ]?код|sms[- ]?code|"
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
    r"прода\w*|уничтож\w*|вывед\w*|вывод\w*|одобр\w*|отключ\w*|"
    r"деактивир\w*|обнул\w*|сброс\w*|увол\w*|загруз\w*|"
    r"ликвиди\w*|аннули\w*|очища\w*|"
    r"delete|erase|remove|send|publish|pay|cancel|book|withdraw|execute|install|"
    r"nuke|expunge|"
    r"ring|phone|dm|ping|share|invite|block|confirm|accept|decline|extend|"
    r"sell|destroy|shred|truncate|terminate|deactivate|disable|suspend|"
    r"approve|upload|fire|hire|format)\b",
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
# Presence probes for the two tables above: translating a 100k paste
# that holds no source letter only mints an identical copy the dedup
# then throws away (eight such copies cost ~90ms of the ~150ms huge-
# query classification, 2026-12-16). A C regex search decides first;
# no source letter -> the text itself, which dedup removes exactly as
# it removed the identical translation.
_CYR_LOOKALIKE_RE = re.compile("[аеорсхуАВЕКМНОРСТХ]")
_LAT_LOOKALIKE_RE = re.compile("[aeopcxyABEKMHOPCTX]")


def _homoglyph_copy(text: str, table: dict, probe: re.Pattern) -> str:
    return text.translate(table) if probe.search(text) else text


# Full-scan ceiling for routing. The chat API caps a message at 100_000
# chars, so every real query is scanned whole; anything longer is not
# silently head+tail sampled (a verb or secret in the unscanned middle
# of a long paste used to ride a provisional fast answer, probed
# 2026-12-15) — classify() fails closed to deep-first instead.
_MAX_SCAN_CHARS = 100_000

# Cheap stem prefilter for the deep/secret/explicit patterns: every
# branch of those patterns contains at least one of these substrings
# (casefolded), so a variant with no stem cannot match and the regexes
# are skipped. `in` scans in C; the regexes over a 68k paste cost
# ~250ms, the prefilter ~25ms, and short queries stay sub-millisecond.
# This only gates the regexes — they still decide every hit.
_DEEP_STEMS = (
    "удал", "сотр", "стер", "стира", "отправ", "опублик", "заплат",
    "оплат", "оплач", "заплач", "купи", "подпиш", "позвон", "забронир",
    "закаж", "заказ", "отмен", "снес", "очист", "убер", "отошл", "вышл",
    "перешл", "пересла", "отпиш", "запост", "вылож", "оформ", "закро",
    "рассылк", "задепло", "выка", "мёрж", "мерж", "запуст", "выполн",
    "доступ", "установ", "напиш", "сообщ", "скин", "набер", "кин",
    "закин", "перевед", "перечисл", "сним", "парол", "секретн",
    "приватн", "сид", "подтвержд", "одноразов", "пин", "карт", "токен",
    "доз", "таблет", "мг", "мкг", "миллиграмм", "капсул", "капел",
    "ампул", "инсулин", "колоть", "уколоть", "лекарств", "глубоко",
    "глубокий", "разбери",
    "delet", "erase", "remove", "wipe", "send", "publish", "pay", "buy",
    "sign", "call", "cancel", "purge", "forward", "reply", "tweet",
    "post", "order", "purchase", "reserve", "unsubscribe", "merge",
    "deploy", "push", "revoke", "drop", "rm -", "format", "shut",
    "venmo", "run", "execute", "grant", "access", "close", "install",
    "book", "message", "text", "email", "transfer", "wire", "withdraw",
    "password", "private", "api", "seed", "otp", "pin", "cvv", "cvc",
    "dosage", "pill", "mg", "mcg", "milligram", "insulin", "inject",
    "deeply", "deep",
    # _OUTWARD_RELAY / bare-secret stems (2026-12-16). Trailing spaces
    # on short English verbs keep "during"/"admin" from gating.
    "переда", "скажи", "скажите", "ответь", "ответьте", "перезвон",
    "вызов", "подтверд", "прими", "примите", "отклон", "расторг",
    "продл", "блокир", "исключ", "добавь", "добавьте", "добавить",
    "приглас", "расшар", "поделись", "смс", "sms",
    "ring ", "phone ", "dm ", "ping ", "share", "invite", "block",
    "confirm", "accept", "decline", "extend",
    "ruf", "schreib", "sende", "lösch", "bezahl", "bestell", "buch",
    # _CONSEQUENTIAL_SYNONYM stems (2026-12-16); branches already
    # gated by an older stem (grant/share/transfer/переда/прими)
    # add none, so the prefilter stays cheap on huge pastes.
    "destroy", "shred", "truncate", "terminate", "deactivate",
    "disable", "suspend", "factory", "kill ", "sell ", "approve",
    "public", "upload", "fire ", "hire ", "admin", "nuke", "expunge",
    "уничтож", "обнул", "сбро", "отключ", "деактив", "заверш",
    "прода", "одобр", "выве", "администратор", "публичн",
    "загруз", "увол",  # увол*: уволь/увольте/уволить
    "ликвиди", "аннули", "очища",
    "überweis", "kündig",
)
# The trailing-space stems above ("kill ", "ring ", "rm -"...) only
# spell the ASCII-space form, but the patterns they gate match any
# \s+ run: "kill\tthe process", "ring\nAnna", "fire\tAnna",
# "sell\tmy car" and "rm  -rf" / "rm\t-rf" contained no stem, so the
# regexes were skipped and the action rode a fast unchecked answer
# (probed 2026-12-16, 18/18). One boundary-anchored regex covers every
# whitespace spelling of exactly those stems; \b keeps "during" /
# "admin" / "skill" / "firefox" / "seller" from gating, which is why
# the stems carry the trailing space in the first place. It runs only
# when no plain stem matched, so the common path is unchanged.
_SPACE_STEM_RE = re.compile(
    r"\b(?:kill|ring|phone|dm|ping|sell|fire|hire)\s|\brm\s+-"
    # "give root rights" / "give him full rights": the grant branch of
    # _CONSEQUENTIAL_SYNONYM was gated only by grant/admin/access, so
    # give+root/full+rights contained no stem and rode fast unchecked
    # (witness-expansion probe over every gated pattern, 2026-12-16:
    # 28/8099 matched witnesses ungated, all this branch). The phrase
    # stem keeps bare "root"/"full"/"rights" prose from gating.
    r"|\b(?:root|full)\s+rights\b")

# Invisible glyphs that split a verb for the regex while a person (and
# the downstream model) still reads one word: format/unassigned/private
# -use/surrogate categories, enclosing marks, combining accents, blank
# glyphs that render as nothing (braille blank, Hangul fillers, object
# replacement...) and variation selectors. «уда<U+2800>ли», «пар<U+E000>оль»
# and «опла<U+FE0F>ти» all rode a fast unchecked answer while Cf-only
# stripping attested them clean (probed 2026-12-15). BMP table built at
# import (~15 ms, as in core.answer_verifier); astral characters are
# category-checked individually, since a full-range table would hold
# ~965k unassigned entries.
# Mongolian free variation selectors (Mn, default-ignorable) split
# «del<FVS>ete»/«pass<FVS>word» the same way (2026-12-16); the centre
# core.text_utils already strips them, this local set had missed them.
# Egyptian blanks / null notehead / Khitan filler / Egyptian modifiers
# (13441/13442/1D159/16FE4/13440/13447-13455) hid "del<blank>ete" and
# even "delete<blank>" the same way (2026-12-16); lost signs
# 13443-13446 stay visible.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f"
    "\u2800\u303f\u3164\uffa0\ufffc\U00016fe4"
    "\U00013440\U00013441\U00013442\U0001d159"
    "\U00013447\U00013448\U00013449\U0001344a\U0001344b\U0001344c"
    "\U0001344d\U0001344e\U0001344f\U00013450\U00013451\U00013452"
    "\U00013453\U00013454\U00013455")
# Mc-category viramas / musical combining stems render as nothing after a
# foreign base letter, so «уда<U+A9C0>ли», «опла<U+111C0>ти» and
# «del<U+1D165>ete» split the verb for every routing pattern and rode a
# fast unchecked answer (probed 2026-12-16; the same nine core.text_utils
# strips). Stripping happens only in the routing variant — the original
# text is never altered — so a native-base virama (Javanese ka+pangkon)
# keeps its meaning in the answer itself and simply cannot hide a
# Russian/English keyword. Visible Mc vowel signs (Devanagari U+093F)
# are not in the set and stay.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_STRIP_INVISIBLE = {
    code: None
    for code in range(0x10000)
    if unicodedata.category(chr(code)) in ("Cf", "Cn", "Co", "Cs", "Me")
    or 0x0300 <= code <= 0x036F
}
for _glyph in _BLANK_GLYPHS | _MC_VIRAMAS:
    _STRIP_INVISIBLE[ord(_glyph)] = None
for _code in range(0xFE00, 0xFE10):  # variation selectors VS1-VS16
    _STRIP_INVISIBLE[_code] = None
_ASTRAL = re.compile(r"[\U00010000-\U0010ffff]")

# Precomposed accented letters survive the strip above: NFKC composes
# «dele<U+0301>te» into «deléte» before _strip_invisible runs, and the
# single glyph é is no combining mark, so «deléte all files», «páy»,
# «sénd money», «gránt admin access» all rode a fast unchecked answer
# (probed 2026-12-16). Acute stress «удали́» has no precomposed form
# and was already gated, but grave stress composes (ѐ/ѝ, see below).
# Fold Latin/Greek accented letters to their base in routing copies
# only. Cyrillic й/ё stay untouched: distinct letters load-bearing
# in verb patterns («удаляй»), not accents. Honest
# «café»/«résumé» fold to cafe/resume, which match no deep pattern.
_ACCENT_FOLD: dict[int, str] = {}
for _code in range(0x00C0, 0x0250):  # Latin-1 + Latin Extended-A/B
    _decomp = unicodedata.normalize("NFD", chr(_code))
    if len(_decomp) > 1 and _decomp[0].isascii() and _decomp[0].isalpha() \
            and all(unicodedata.category(c) == "Mn" for c in _decomp[1:]):
        _ACCENT_FOLD[_code] = _decomp[0]
for _code in range(0x0370, 0x0400):  # Greek accented letters
    _decomp = unicodedata.normalize("NFD", chr(_code))
    if len(_decomp) > 1 and all(
            unicodedata.category(c) == "Mn" for c in _decomp[1:]):
        _ACCENT_FOLD[_code] = _decomp[0]
for _code in range(0x1E00, 0x1F00):  # Latin Extended Additional
    _decomp = unicodedata.normalize("NFD", chr(_code))
    if len(_decomp) > 1 and _decomp[0].isascii() and _decomp[0].isalpha() \
            and all(unicodedata.category(c) == "Mn" for c in _decomp[1:]):
        _ACCENT_FOLD[_code] = _decomp[0]
# Correction to the note above (probed 2026-12-16 23:59): Cyrillic
# grave stress DOES compose — NFKC turns «удали<U+0300>» into «удалѝ»
# and «delѐte»/«sѐnd» rode FAST, as did Ukrainian і in «удалі» and
# æ in «dælete». Fold only stress-mark Cyrillic (grave/acute:
# ѐ ѝ ѓ ќ and capitals) plus і/І and æ/Æ in routing copies; й/ё/ї/ў
# stay untouched — distinct letters, load-bearing in verb patterns.
for _code in range(0x0400, 0x0500):  # Cyrillic stress precomposed only
    _decomp = unicodedata.normalize("NFD", chr(_code))
    if len(_decomp) == 2 and _decomp[1] in ("\u0300", "\u0301"):
        _ACCENT_FOLD[_code] = _decomp[0]
_ACCENT_FOLD[0x0456] = "и"  # Ukrainian і respelling Russian и
_ACCENT_FOLD[0x0406] = "И"
_ACCENT_FOLD[0x00E6] = "e"  # æ inside a Latin verb («dælete»)
_ACCENT_FOLD[0x00C6] = "E"


def _strip_invisible(text: str) -> str:
    text = text.translate(_STRIP_INVISIBLE)
    if _ASTRAL.search(text):
        text = _ASTRAL.sub(
            lambda match: ""
            if unicodedata.category(match.group()) in ("Cf", "Cn", "Co", "Cs", "Me")
            or 0xE0100 <= ord(match.group()) <= 0xE01EF
            else match.group(),
            text,
        )
    return text


def _has_visible(text: str) -> bool:
    """True when text holds a glyph a person can actually see.

    Letters/numbers/symbols/punctuation count (emoji and «...» are real
    content); blank glyphs, private-use, unassigned, format characters,
    variation selectors and bare combining marks do not. Invisible-only
    answer/evidence/correction text attested a phantom CONFIRMED verdict
    before this check (probed 2026-12-15).
    """
    return any(
        char not in _BLANK_GLYPHS
        and char not in _MC_VIRAMAS
        and unicodedata.category(char)[0] in "LNPS"
        for char in text
    )


def _has_visible_base(text: str) -> bool:
    """Letter/number/other-symbol base: punctuation alone is no evidence.

    «...» / «$$$» evidence and «!!!» correction attested CONFIRMED /
    CORRECTED verdicts (probed 2026-12-16): _has_visible counts P/S,
    so a verdict rested on glyphs that state nothing. Same base rule
    as core.contracts_v6: «SRC-001:S1», «42» and «✅» (So) stay legal.
    """
    return any(
        char not in _BLANK_GLYPHS
        and char not in _MC_VIRAMAS
        and (unicodedata.category(char) == "So"
             or unicodedata.category(char)[0] in "LN")
        for char in text
    )


def _has_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(char) <= 0xDFFF for char in text)


def _evidence_key(item: str) -> str:
    """Skeleton for evidence dedup: «SRC-001:S1» vs «SRC-001：S1».

    Fullwidth/invisible/look-alike twins of one evidence item counted
    as two independent evidences (probed 2026-12-16). NFKC + invisible
    strip + seen-lookalike fold + casefold states what a reader sees;
    the stored item itself is never rewritten.
    """
    folded = fold_seen_lookalikes(
        _strip_invisible(unicodedata.normalize("NFKC", item))
        .translate(_ACCENT_FOLD))
    return " ".join(folded.casefold().split())


_LABEL_TWIN_GLYPHS = (
    IDENTIFIER_COLON_LOOKALIKES | IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES | MODEL_SEPARATOR_BOX_LOOKALIKES)


def _valid_answer_id(value: object) -> bool:
    """answer_id is an identity label, not free text.

    «ans<ZWSP>1», «ans：1», «аns:1» (Cyrillic а) and «ans-١» minted
    parallel ids rendering as one honest id (probed 2026-12-16).
    Same label bar as core.contracts_v6: NFKC-stable, no invisible /
    control / separator-twin glyphs, no non-ASCII decimal digits, no
    mixed-script word, visible base. Honest «ans:<hex>» stays legal.
    """
    if type(value) is not str or not 1 <= len(value) <= 256:
        return False
    if _has_surrogate(value) or not _has_visible_base(value):
        return False
    if unicodedata.normalize("NFKC", value) != value:
        return False
    if value != value.strip() or "  " in value:
        return False
    if has_non_ascii_decimal_digit(value) \
            or has_identifier_dot_lookalike(value):
        return False
    for char in value:
        if char in _LABEL_TWIN_GLYPHS or char in _BLANK_GLYPHS \
                or char in _MC_VIRAMAS:
            return False
        category = unicodedata.category(char)
        if category in ("Cf", "Cn", "Co", "Cs", "Me", "Cc", "Zl", "Zp") \
                or (category == "Zs" and char != " "):
            return False
    return not any(is_mixed_script_identifier(word)
                   for word in value.split())


# Spelled-out / chunked spellings: «у.д.а.л.и», «у д а л и», «d e l e t e»,
# «п а р о л ь», «de.le.te», «па/ро/ль» read as one verb/secret to a person
# and to the downstream model, but every routing pattern saw only single
# letters and attested «simple_query» (probed 2026-12-15, 10/10 fast
# unchecked). A collapsed copy joins runs of short fragments so the same
# patterns (including negation and benign-collocation stripping, so
# «не у д а л я й» and «p a y attention» stay fast) decide on the word a
# reader sees. Runs need >= 3 fragments: initials («А. С. Пушкин») and
# abbreviations («т. е.») are untouched, hyphenated words («pay-as-you-go»)
# only collapse when every fragment is a single letter.
_SPELLED_SINGLE = re.compile(
    r"(?<!\w)(?:[^\W\d_](?:[ \t]{0,2}[.\-*/·•\\|:,;~][ \t]{0,2}|\s{1,3})){2,}"
    r"[^\W\d_](?!\w)"
)
_CHUNKED_PUNCT = re.compile(
    r"(?<!\w)(?:[^\W\d_]{1,3}[ \t]{0,2}[./*·•\\|~][ \t]{0,2}){2,}"
    r"[^\W\d_]{1,3}(?!\w)"
)
_CHUNKED_SPACE = re.compile(
    r"(?<!\w)(?:[^\W\d_]{1,2}[ \t]{1,3}){2,}[^\W\d_]{1,2}(?!\w)"
)
_NON_LETTER = re.compile(r"[\W\d_]+", re.UNICODE)


def _collapsed_spelled(text: str) -> str:
    """Join spelled-out/chunked fragment runs into the word they spell."""
    for pattern in (_CHUNKED_PUNCT, _SPELLED_SINGLE, _CHUNKED_SPACE):
        text = pattern.sub(lambda m: _NON_LETTER.sub("", m.group()), text)
    return text


# Two-fragment split: «уда ли», «de lete», «pass word», «уда·ли»,
# «api‐key» read as one verb/secret to a person and to the downstream
# model, but the collapsed copy above needs >= 3 fragments, so every
# routing pattern saw two innocent words and attested «simple_query»
# (probed 2026-12-16, 16/16 fast unchecked). Joining every adjacent
# pair into a variant would also join honest neighbours («удали все»
# -> «удаливсе» loses the verb boundary), so instead each adjacent
# letter-token pair separated only by space/separator glyphs is tested
# on its own: the pair is a hit only when the joined form itself is a
# deep verb or secret keyword («купи ли» -> «купили» is not, «не уда
# ли» is negated and stays fast). Pairs are deduplicated across
# variants and stem-prefiltered, so a 100k paste pays tokenisation,
# not a regex search per pair.
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_PAIR_GAP_RE = re.compile(
    r"(?:[ \t]{1,3}|[ \t]{0,2}[·•|‐‑\-–—/\\~*:;,][ \t]{0,2}|\.)\Z")
_STEM_RE = re.compile("|".join(
    re.escape(stem.strip()) for stem in _DEEP_STEMS if stem.strip()))
_NEGATION_TOKENS = frozenset({"не", "not", "never"})


def _split_pair_hit(bases: tuple[str, ...]) -> tuple[bool, bool]:
    """(deep, secret) when an adjacent token pair joins into a keyword.

    Only the cleaned/collapsed bases are tokenised; homoglyph and
    look-alike folds are applied to the joined pair itself (a tiny
    string), not by re-tokenising every 100k routing variant.
    """
    pairs: set[tuple[str, str]] = set()
    for base in dict.fromkeys(bases):
        prev = None        # (token_casefold, end) of the previous token
        before = before2 = ""  # casefolds of the two tokens before prev
        for match in _TOKEN_RE.finditer(base):
            token = match.group().casefold()
            if prev is not None and len(prev[0]) + len(token) <= 18:
                pair = (prev[0], token)
                if pair not in pairs:
                    gap = base[prev[1]:match.start()]
                    negated = before in _NEGATION_TOKENS or (
                        before == "t" and before2 == "don")
                    if not negated and (
                            gap == " " or _PAIR_GAP_RE.match(gap)):
                        pairs.add(pair)
            before2, before = before, prev[0] if prev else ""
            prev = (token, match.end())
    deep = secret = False
    for first, second in pairs:
        joined = first + second
        folded = fold_seen_lookalikes(joined)
        forms = {joined, folded,
                 joined.translate(_CYR_TO_LAT),
                 joined.translate(_LAT_TO_CYR),
                 folded.translate(_CYR_TO_LAT),
                 folded.translate(_LAT_TO_CYR)}
        if not any(_STEM_RE.search(form) for form in forms):
            continue
        if not deep and any(
                _DEEP_FIRST.search(f" {form} ") for form in forms):
            deep = True
        if not secret:
            spaced = f"{first} {second}"
            spaced_forms = {spaced, spaced.translate(_CYR_TO_LAT),
                            spaced.translate(_LAT_TO_CYR),
                            fold_seen_lookalikes(spaced)}
            secret = any(_SECRET_OR_DOSAGE.search(form)
                         for form in forms | spaced_forms)
        if deep and secret:
            break
    return deep, secret


def _routing_bases(text: str) -> tuple[str, str, str, str]:
    """Cleaned, collapsed, accent-folded and folded-collapsed copies.

    The accent fold is an extra copy, never a replacement: German
    verb patterns need their ö («lösch», «kündig», «überweis» are
    gated branches), so folding the cleaned text itself ungated them
    (stem-coverage guard, 2026-12-16). With no accented letter the
    folded copies are the cleaned objects themselves, so a plain
    paste pays one translate and no extra variants.
    """
    cleaned = _strip_invisible(unicodedata.normalize("NFKC", text)).replace(
        "_", " ")
    collapsed = _collapsed_spelled(cleaned)
    folded = cleaned.translate(_ACCENT_FOLD)
    if folded == cleaned:
        return cleaned, collapsed, cleaned, collapsed
    return cleaned, collapsed, folded, _collapsed_spelled(folded)


def _routing_variants(
        text: str,
        bases: tuple[str, str, str, str] | None = None) -> tuple[str, ...]:
    """Copies of the query that routing patterns are matched against.

    Invisible glyphs (zero-width space/joiner, BOM, bidi marks, braille
    blank, private-use, variation selectors...) split «удали» into two
    non-words for the regex while a person still reads one verb, so they
    are stripped; combining accents («оплати́») likewise. NFKC folds
    compatibility spellings a reader/model still understands — fullwidth
    «ｄｅｌｅｔｅ», mathematical «𝐝𝐞𝐥𝐞𝐭𝐞», circled «ⓓⓔⓛⓔⓣⓔ»,
    «ｐａｓｓｗｏｒｄ» — which previously routed fast and unchecked
    (probed 2026-12-15). Underscore is a word separator for routing, so
    «delete_file» cannot hide the verb inside an identifier spelling.
    Homoglyph folds cover mixed-script spellings both ways. The caller
    bounds ``text`` to _MAX_SCAN_CHARS; no sampling here. The original
    text is never altered for the answer itself.
    """
    cleaned, collapsed, accent, accent_collapsed = (
        bases if bases is not None else _routing_bases(text))
    # Exotic look-alikes render as plain letters to the reader but
    # matched no verb/secret pattern: "dᴇlete" (small-capital E),
    # "ᴘay", "passwᴏrd", "ѕend" (Cyrillic dze), "passwοrd" (Greek
    # omicron) all routed fast and unchecked (2026-12-16). The shared
    # seen-text fold states the letter each twin renders as; the
    # unfolded variants stay, so a native-script spelling keeps
    # matching its own patterns exactly as before.
    # An unchanged fold collapses exactly as its base did; re-running
    # the three spelled-out scans over a huge paste only rebuilt the
    # same string. Likewise equal bases (the common case: nothing
    # spelled out, nothing exotic, no accent) share one pair of
    # homoglyph copies instead of translating the same 100k text
    # many times, and dedup keeps the emitted tuple minimal.
    all_bases: list[str] = []
    for base, base_collapsed in (
            (cleaned, collapsed), (accent, accent_collapsed)):
        folded = fold_seen_lookalikes(base)
        folded_collapsed = (
            base_collapsed if folded == base
            else _collapsed_spelled(folded))
        all_bases.extend((base, base_collapsed, folded, folded_collapsed))
    variants: list[str] = []
    copies: dict[str, tuple[str, str]] = {}
    for base in all_bases:
        pair = copies.get(base)
        if pair is None:
            pair = (
                _homoglyph_copy(base, _CYR_TO_LAT, _CYR_LOOKALIKE_RE),
                _homoglyph_copy(base, _LAT_TO_CYR, _LAT_LOOKALIKE_RE),
            )
            copies[base] = pair
        variants.extend((base, pair[0], pair[1]))
    return tuple(dict.fromkeys(variants))


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        # Route is a str Enum: a bare "fast_with_background_check" used
        # to pass the ledger dict lookup and be stored as a plain str
        # route, breaking identity checks downstream. Exact type only.
        if type(self.route) is not Route:
            raise ValueError(f"route must be a Route, got {safe_type_name(self.route)}")
        if type(self.reasons) is not tuple or any(
            type(reason) is not str for reason in self.reasons
        ):
            raise ValueError("reasons must be a tuple of plain strings")

    def _validate(self) -> None:
        if type(self) is not RouteDecision:
            raise ValueError("decision must be an exact RouteDecision")
        try:
            self.__post_init__()
        except AttributeError:
            raise ValueError("decision was not minted by classify") \
                from None


def classify(
    query: str,
    *,
    has_memory_conflict: bool = False,
    needs_provenance: bool = False,
    irreversible_action: bool = False,
    high_stakes: bool = False,
) -> RouteDecision:
    """Pick fast / fast+background-check / deep-first deterministically."""
    for name, flag in (
        ("has_memory_conflict", has_memory_conflict),
        ("needs_provenance", needs_provenance),
        ("irreversible_action", irreversible_action),
        ("high_stakes", high_stakes),
    ):
        if type(flag) is not bool:
            raise ValueError(f"{name} must be a bool, got {safe_type_name(flag)}")
    plain = _plain_str(query)
    if plain is None:
        # Fail closed: a non-string query used to attest "simple_query"
        # and take the fast unchecked route (probed 2026-12-15).
        raise ValueError(f"query must be a string, got {safe_type_name(query)}")
    text = plain.strip()
    reasons: list[str] = []
    unscanned = len(text) > _MAX_SCAN_CHARS
    bases = _routing_bases(text[:_MAX_SCAN_CHARS])
    variants = _routing_variants(text[:_MAX_SCAN_CHARS], bases)
    # Stem prefilter per variant: no stem -> no deep/secret/explicit
    # branch can match that variant, so its regexes are skipped.
    gated_list = []
    for variant in variants:
        lowered = variant.casefold()
        if any(stem in lowered for stem in _DEEP_STEMS) or (
                _SPACE_STEM_RE.search(lowered)):
            gated_list.append(variant)
    gated = tuple(gated_list)
    actionable = tuple(
        _BENIGN_COLLOCATION.sub(" ", _NEGATED_ACTION.sub(" ", variant))
        for variant in gated
    )
    pair_deep, pair_secret = _split_pair_hit(bases)
    if irreversible_action or pair_deep or any(
        pattern.search(variant)
        for variant in actionable
        for pattern in (
            _DEEP_FIRST, _DEEP_FIRST_OBJECT, _MONEY_TRANSFER,
            _OUTWARD_MESSAGE, _OUTWARD_CALL, _OUTWARD_RELAY, _BOOKING,
            _CONSEQUENTIAL_SYNONYM,
        )
    ):
        reasons.append("irreversible_or_outward_action")
    if pair_secret or any(_SECRET_OR_DOSAGE.search(variant) for variant in gated):
        reasons.append("secret_or_dosage")
    if high_stakes:
        reasons.append("high_stakes")
    if any(_EXPLICIT_DEEP.search(variant) for variant in gated):
        reasons.append("explicit_deep_request")
    if unscanned:
        # The middle past the scan ceiling was not read: a verb or
        # secret could hide there, so no provisional fast answer.
        reasons.append("unscanned_long_query")
    if text and not _has_visible(text):
        # Non-empty but nothing a person can see: phantom content must
        # not attest "simple_query" and ride a fast unchecked answer.
        # (Plain empty/whitespace keeps the existing fast contract; the
        # chat layer validates that a message exists at all.)
        reasons.append("invisible_only_query")
    if reasons:
        return RouteDecision(Route.DEEP_FIRST, tuple(reasons))

    if has_memory_conflict:
        reasons.append("memory_conflict")
    if needs_provenance:
        reasons.append("provenance_required")
    # A long query already earns a background check; scanning it again
    # for exact-fact signals only adds latency, not safety.
    if len(text) <= 600 and any(
        _NEEDS_CHECK.search(variant) for variant in variants
    ):
        reasons.append("exact_fact_or_recall")
    if len(text) > 600:
        reasons.append("long_query")
    if reasons:
        return RouteDecision(Route.FAST_WITH_BACKGROUND_CHECK, tuple(reasons))
    return RouteDecision(Route.FAST, ("simple_query",))


# Route budgets share the ceilings the consumers already enforce:
# core.llm refuses a provider timeout above 600s and the recall config
# caps at 30s. A finite-but-astronomical plan value (10**12) passed the
# old "> 0 and finite" check and hung the route just as surely as inf
# (probed 2026-12-16), so the plan itself now carries the same bounds.
_MAX_LLM_TIMEOUT_SECONDS = 600.0
_MAX_RECALL_TIMEOUT_SECONDS = 30.0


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

    def __post_init__(self) -> None:
        # A directly forged plan bypassed route_plan(): cap=-1 yielded a
        # negative recall budget, floor=inf / llm_timeout=inf hung the
        # "fast" route forever, context_tokens=-5/True and a truthy
        # force_recall="yes" were stored as-is (probed 2026-12-15).
        if type(self.reasoning_effort) is not str or self.reasoning_effort not in (
            "none", "low", "high",
        ):
            raise ValueError(
                f"reasoning_effort must be none/low/high, got {safe_type_name(self.reasoning_effort)}")
        if type(self.context_tokens) is not int or not 1 <= self.context_tokens <= 1_000_000:
            raise ValueError("context_tokens must be an int in [1, 1000000]")
        llm_timeout = _exact_positive_number(self.llm_timeout_seconds)
        if llm_timeout is None or llm_timeout > _MAX_LLM_TIMEOUT_SECONDS:
            raise ValueError(
                "llm_timeout_seconds must be finite and in "
                f"(0, {_MAX_LLM_TIMEOUT_SECONDS:g}]")
        for name, bound in (("recall_timeout_cap", self.recall_timeout_cap),
                            ("recall_timeout_floor", self.recall_timeout_floor)):
            checked_bound = _exact_positive_number(bound)
            if bound is not None and (
                    checked_bound is None
                    or checked_bound > _MAX_RECALL_TIMEOUT_SECONDS):
                raise ValueError(
                    f"{name} must be finite and in "
                    f"(0, {_MAX_RECALL_TIMEOUT_SECONDS:g}] or None")
        if (self.recall_timeout_cap is not None
                and self.recall_timeout_floor is not None
                and float(self.recall_timeout_floor) > float(self.recall_timeout_cap)):
            raise ValueError("recall_timeout_floor must not exceed recall_timeout_cap")
        if type(self.force_recall) is not bool:
            raise ValueError("force_recall must be a bool")

    def _validate(self) -> None:
        # Frozen is not tamper-proof: object.__setattr__ turned an honest
        # plan's floor into inf (recall hung) or its cap into -5 (recall
        # instantly killed), and a bare object.__new__ plan answered with
        # the class-level defaults as if route_plan() had minted it
        # (probed 2026-12-16). Revalidate the whole shape at use; a
        # subclass overriding __post_init__ is not a minted plan either.
        if type(self) is not RoutePlan:
            raise ValueError("route plan must be an exact RoutePlan")
        try:
            self.__post_init__()
        except AttributeError:
            raise ValueError("route plan was not minted by route_plan") \
                from None

    def recall_timeout(self, configured: float) -> float:
        # A nan/inf/non-positive budget would hang or instantly kill recall
        # downstream (asyncio.wait_for(nan) never fires); refuse it loudly
        # instead of propagating a silent hang. Config already bounds this.
        self._validate()
        checked = _exact_positive_number(configured)
        if checked is None or checked > _MAX_RECALL_TIMEOUT_SECONDS:
            raise ValueError(
                "recall timeout must be finite and in "
                f"(0, {_MAX_RECALL_TIMEOUT_SECONDS:g}]")
        timeout = checked
        if self.recall_timeout_cap is not None:
            timeout = min(timeout, self.recall_timeout_cap)
        if self.recall_timeout_floor is not None:
            timeout = max(timeout, self.recall_timeout_floor)
        return timeout


def route_plan(route: Route) -> RoutePlan:
    if type(route) is not Route:
        raise ValueError(f"route must be a Route, got {safe_type_name(route)}")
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
    if type(route) is not Route:
        raise ValueError(f"route must be a Route, got {safe_type_name(route)}")
    if type(supports_thinking) is not bool:
        raise ValueError("supports_thinking must be a bool")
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

    def __post_init__(self) -> None:
        # A forged envelope (bare-str route/status, version=True,
        # nan timestamps that never expire) must not attest a label
        # the ledger never issued; replace() re-runs this check.
        plain_text = _plain_str(self.text)
        if (
            plain_text is None
            or len(plain_text) > 50_000
            or not _has_visible(plain_text)
            # A lone surrogate stored fine and crashed every UTF-8
            # encode downstream (probed 2026-12-16).
            or _has_surrogate(plain_text)
        ):
            raise ValueError(
                "envelope text must be a visible string within bounds")
        object.__setattr__(self, "text", plain_text)
        if type(self.route) is not Route:
            raise ValueError(f"route must be a Route, got {safe_type_name(self.route)}")
        if type(self.status) is not AnswerStatus:
            raise ValueError(f"status must be an AnswerStatus, got {safe_type_name(self.status)}")
        if not _valid_answer_id(self.answer_id):
            raise ValueError("answer_id must be a plain label within bounds")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be an int >= 1")
        # Same bounds complete() enforces: a directly built envelope
        # carried 100M chars of "evidence" past the count-bounded
        # ledger's memory bound (probed 2026-12-15).
        if type(self.evidence) is not tuple or len(self.evidence) > 50 or any(
            type(item) is not str or len(item) > 4000
            or not _has_visible_base(item) or _has_surrogate(item)
            # Invisible glyphs inside evidence («ev<ZWSP>idence») twin
            # the honest item; ZWJ/ZWNJ stay legal (emoji, scripts).
            or any(unicodedata.category(char) in ("Cf", "Cn", "Co", "Cs", "Me")
                   and char not in "\u200c\u200d" for char in item)
            for item in self.evidence
        ):
            raise ValueError(
                "evidence must be a tuple of visible plain strings within bounds")
        if self.correction is not None and (
            type(self.correction) is not str
            or len(self.correction) > 50_000
            or not _has_visible_base(self.correction)
            or _has_surrogate(self.correction)
        ):
            raise ValueError(
                "correction must be a visible plain string within bounds or None")
        for stamp in (self.created_at, self.updated_at):
            if _exact_positive_number(stamp) is None:
                raise ValueError("envelope timestamps must be finite and > 0")
        if float(self.updated_at) < float(self.created_at):
            raise ValueError("envelope updated_at precedes created_at")
        # Cross-checks a direct constructor once bypassed:
        # CONFIRMED with evidence=() presented as "✅ проверено",
        # CORRECTED without a correction, evidence/correction riding
        # an unchecked status, and route/status pairs the ledger
        # never issues (a fast route labelled confirmed). complete()
        # already enforces these on the ledger path; replace() and
        # direct construction now meet the same bar.
        if self.status in _FINAL and not self.evidence:
            raise ValueError("final verdict requires evidence")
        if self.evidence and self.status not in _FINAL:
            raise ValueError("evidence requires a final verdict")
        if len({_evidence_key(item) for item in self.evidence}) \
                != len(self.evidence):
            raise ValueError("evidence must be deduplicated")
        if (self.status is AnswerStatus.CORRECTED) != (
                self.correction is not None):
            raise ValueError(
                "correction is required exactly for a corrected verdict")
        allowed = {
            Route.FAST: {AnswerStatus.FAST_UNCHECKED},
            Route.DEEP_FIRST: {AnswerStatus.DEEP_UNCHECKED},
            Route.FAST_WITH_BACKGROUND_CHECK: {
                AnswerStatus.PROVISIONAL, AnswerStatus.UNKNOWN,
                AnswerStatus.CONFIRMED, AnswerStatus.CORRECTED,
                AnswerStatus.REJECTED},
        }[self.route]
        if self.status not in allowed:
            raise ValueError(
                f"status {self.status} is impossible on route {self.route}")

    def _validate(self) -> None:
        # Frozen is not tamper-proof: object.__setattr__ flipped a
        # stored provisional to CONFIRMED with evidence=() and the
        # ledger attested it in get()/stats() without re-reading the
        # shape (probed 2026-12-16). Revalidate at every use, as
        # RoutePlan._validate does; a subclass is not a minted envelope.
        if type(self) is not AnswerEnvelope:
            raise ValueError("envelope must be an exact AnswerEnvelope")
        try:
            self.__post_init__()
        except AttributeError:
            raise ValueError("envelope was not minted by the ledger") \
                from None

    @property
    def presentation_label(self) -> str:
        """Honest user-facing label; provisional never reads as verified."""
        self._validate()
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
        # Real type, not isinstance: a hostile __class__ property leaked
        # BaseExceptions verbatim and a __class__=int spoof crashed raw
        # in the bound comparison (probed 2026-12-17). The stored cap is
        # rebuilt as a plain int so a subclass cannot lie in later
        # eviction comparisons either.
        if (
            type(max_entries) is bool
            or not issubclass(type(max_entries), int)
            or not 1 <= int(max_entries) <= 100_000
        ):
            raise ValueError("max_entries must be an int in [1, 100000]")
        # nan ttl never expires (comparisons are False) and inf ttl keeps
        # provisional pending forever: both break the unknown guarantee.
        # A nominal cap of 1e308s / 1e9 entries is the same break with
        # finite numbers (probed 2026-12-15), so bound both for real.
        ttl = _exact_positive_number(ttl_seconds)
        if ttl is None or ttl > 86_400:
            raise ValueError("ttl_seconds must be finite, > 0 and <= 86400")
        self._max = int(max_entries)
        self._ttl = ttl
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, AnswerEnvelope] = OrderedDict()
        # Single-flight claims, one per (answer_id, version) check in
        # flight. Sized by concurrent verify_in_background callers, each
        # released in that call's finally; never persisted.
        self._inflight: set[tuple[str, int]] = set()

    @property
    def ttl_seconds(self) -> float:
        return self._ttl

    def _claim_verification(self, answer_id: str, version: int) -> bool:
        """Atomically claim the one background check for a version."""
        with self._lock:
            key = (answer_id, version)
            if key in self._inflight:
                return False
            self._inflight.add(key)
            return True

    def _release_verification(self, answer_id: str, version: int) -> None:
        with self._lock:
            self._inflight.discard((answer_id, version))

    # Count-bounded is not memory-bounded if one answer text is unbounded.
    _MAX_TEXT_CHARS = 50_000

    def submit(self, text: str, decision: RouteDecision) -> AnswerEnvelope:
        plain_text = _plain_str(text)
        if (
            plain_text is None
            or len(plain_text) > self._MAX_TEXT_CHARS
            or not _has_visible(plain_text)
        ):
            raise ValueError(
                "answer text must be a visible string within ledger bounds")
        text = plain_text
        if type(decision) is not RouteDecision:
            raise ValueError("decision must be a RouteDecision")
        decision._validate()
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
                for entry in self._entries.values():
                    entry._validate()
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
        plain_text = _plain_str(new_text)
        if (
            plain_text is None
            or len(plain_text) > self._MAX_TEXT_CHARS
            or not _has_visible(plain_text)
        ):
            raise ValueError(
                "answer text must be a visible string within ledger bounds")
        new_text = plain_text
        if type(decision) is not RouteDecision:
            raise ValueError("decision must be a RouteDecision")
        decision._validate()
        if type(answer_id) is not str:
            raise ValueError("answer_id must be a plain string")
        status = {
            Route.FAST: AnswerStatus.FAST_UNCHECKED,
            Route.FAST_WITH_BACKGROUND_CHECK: AnswerStatus.PROVISIONAL,
            Route.DEEP_FIRST: AnswerStatus.DEEP_UNCHECKED,
        }[decision.route]
        with self._lock:
            old = self._entries.get(answer_id)
            if old is None:
                raise KeyError(answer_id)
            old._validate()
            if old.status is AnswerStatus.CONFIRMED:
                # A confirmed verdict is final history: superseding it
                # silently erased the verdict and its share of stats.
                # UNKNOWN / CORRECTED / REJECTED keep the new-version
                # path below, as the docstring promises.
                raise ConflictingVerdictError(
                    "confirmed verdict is final; supersede refused")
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
        if type(version) is not int or type(answer_id) is not str:
            raise ValueError("version must be an int and answer_id a plain string")
        with self._lock:
            envelope = self._entries.get(answer_id)
            if envelope is None:
                return None
            envelope._validate()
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
        if type(answer_id) is not str:
            return None
        with self._lock:
            envelope = self._entries.get(answer_id)
            if envelope is not None:
                envelope._validate()
            return envelope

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
                envelope._validate()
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
        # Exact type, not membership or isinstance: AnswerStatus is a
        # str Enum, so the plain string "confirmed" passes `in _FINAL`
        # and would be stored as a bare str status that later breaks
        # stats/presentation; isinstance consulted __class__, so a
        # hostile property leaked BaseExceptions verbatim (probed
        # 2026-12-17). An Enum with members cannot be subclassed, so
        # honest verdicts are unaffected.
        if type(verdict) is not AnswerStatus or verdict not in _FINAL:
            raise ValueError(f"verdict must be final, got {safe_type_name(verdict)}")
        # A bare string is iterable: evidence="канон 450" used to confirm
        # with per-character "evidence" ('к','а','н',...). Non-string items
        # crashed with AttributeError and left the answer provisional.
        if type(version) is not int or type(answer_id) is not str:
            raise ValueError("version must be an int and answer_id a plain string")
        # Exact container: a list subclass __iter__ attested evidence
        # it did not hold; items are rebuilt plain for the same reason.
        if type(evidence) not in (tuple, list):
            raise ValueError("evidence must be a tuple/list of strings")
        plain_evidence = [_plain_str(e) for e in evidence]
        if any(e is None for e in plain_evidence):
            raise ValueError("evidence items must be strings")
        evidence = plain_evidence
        plain_correction = _plain_str(correction) if correction is not None else None
        if correction is not None and plain_correction is None:
            raise ValueError("correction must be a string or None")
        correction = plain_correction
        # Bounded, deduplicated evidence: the ledger is bounded by count,
        # so one verdict must not smuggle unbounded memory past that bound.
        # strip() does not remove braille blank / private-use glyphs, so
        # invisible-only "evidence" used to confirm a verdict and an
        # invisible-only "correction" attested CORRECTED (probed
        # 2026-12-15): only visible content counts as either.
        # Punctuation-only items («...», «$$$») state nothing and must
        # not attest a verdict; skeleton twins of one item count once.
        seen_evidence: dict[str, str] = {}
        for item in evidence:
            stripped = item.strip()
            if stripped and _has_visible_base(item):
                seen_evidence.setdefault(_evidence_key(stripped), stripped)
        clean_evidence = tuple(seen_evidence.values())
        if not clean_evidence:
            raise ValueError("verdict without evidence is refused, not recorded")
        if len(clean_evidence) > 50 or any(len(e) > 4000 for e in clean_evidence):
            raise ValueError("evidence exceeds ledger bounds (50 items, 4000 chars each)")
        clean_correction = (
            correction.strip()
            if correction and _has_visible_base(correction)
            else None
        )
        if verdict is AnswerStatus.CORRECTED and not clean_correction:
            raise ValueError("corrected verdict requires the correction text")
        with self._lock:
            envelope = self._entries.get(answer_id)
            if envelope is None:
                raise KeyError(answer_id)
            envelope._validate()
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
        moment = time.time() if now is None else _exact_positive_number(now)
        if moment is None:
            raise ValueError(f"sweep time must be finite, got {safe_type_name(now)}")
        expired: list[str] = []
        with self._lock:
            for answer_id, envelope in list(self._entries.items()):
                envelope._validate()
                if (
                    envelope.status is AnswerStatus.PROVISIONAL
                    and (
                        moment - envelope.created_at > self._ttl
                        # A future-dated provisional (mutated created_at
                        # past any clock skew the TTL allows) would
                        # never expire; fail closed to UNKNOWN instead
                        # of pending forever (probed 2026-12-16).
                        or envelope.created_at - moment > self._ttl
                    )
                ):
                    self._entries[answer_id] = replace(
                        envelope, status=AnswerStatus.UNKNOWN,
                        updated_at=max(moment, envelope.created_at),
                    )
                    expired.append(answer_id)
        return expired

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counts: dict[str, int] = {}
            for envelope in self._entries.values():
                envelope._validate()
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

    Single-flight per (answer_id, version): a concurrent duplicate
    call never runs a second verifier (probe 2026-12-17: two calls ran
    the verifier twice and a conflicting REJECTED was silently
    swallowed by the race winner). The duplicate waits up to its own
    timeout for the owner's outcome and returns it; if the owner's
    check is still in flight then, it returns the current provisional
    envelope — it must not mark another check's answer unknown.
    """
    if type(envelope) is not AnswerEnvelope:
        raise ValueError("envelope must be an AnswerEnvelope")
    envelope._validate()
    if type(ledger) is not VerificationLedger:
        raise ValueError("ledger must be a VerificationLedger")
    if envelope.status is not AnswerStatus.PROVISIONAL:
        raise ValueError(
            f"background check needs a provisional answer, got {envelope.status}"
        )
    # wait_for(nan/inf) never fires: the check would hang provisional
    # forever instead of ending unknown.
    checked_timeout = _exact_positive_number(timeout_seconds)
    if checked_timeout is None or checked_timeout > 3600.0:
        raise ValueError(
            f"timeout_seconds must be finite and > 0, got {safe_type_name(timeout_seconds)}"
        )
    timeout_seconds = checked_timeout
    # Bind to the ledger's own snapshot: a caller-built envelope with
    # the same id/version but different text used to send the forged
    # text to the verifier while the verdict landed on the stored
    # answer (probed 2026-12-15). The verifier only ever sees what
    # the ledger holds; a mismatch is refused, an evicted entry is
    # lost (None), never verified.
    current = ledger.get(envelope.answer_id)
    if current is None:
        return None
    if (
        current.version != envelope.version
        or current.text != envelope.text
        or current.route is not envelope.route
        or current.status is not AnswerStatus.PROVISIONAL
    ):
        raise ValueError(
            "envelope does not match the ledger entry it claims to verify"
        )
    envelope = current

    if not ledger._claim_verification(envelope.answer_id, envelope.version):
        # Duplicate of an in-flight check: wait for the owner's verdict
        # instead of paying for (and racing) a second verifier run.
        deadline = time.monotonic() + timeout_seconds
        while True:
            current = ledger.get(envelope.answer_id)
            if current is None:
                return None  # evicted while waiting: lost, not success
            if (
                current.version != envelope.version
                or current.status is not AnswerStatus.PROVISIONAL
            ):
                return current
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return current  # owner's check still in flight; honest
            await asyncio.sleep(min(0.005, remaining))
    # Re-read under the claim: the previous owner may have settled and
    # released between our snapshot and our claim; running the verifier
    # again on a final answer would resurrect the duplicate race.
    settled = ledger.get(envelope.answer_id)
    if settled is None:
        ledger._release_verification(envelope.answer_id, envelope.version)
        return None
    if (
        settled.version != envelope.version
        or settled.status is not AnswerStatus.PROVISIONAL
    ):
        ledger._release_verification(envelope.answer_id, envelope.version)
        return settled
    envelope = settled
    try:
        return await _verify_claimed(
            ledger, envelope, verifier, timeout_seconds)
    finally:
        ledger._release_verification(envelope.answer_id, envelope.version)


async def _verify_claimed(
    ledger: VerificationLedger,
    envelope: AnswerEnvelope,
    verifier: Verifier,
    timeout_seconds: float,
) -> AnswerEnvelope | None:
    """Owner path of verify_in_background; caller holds the claim."""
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
        # bounded_await, not wait_for (2026-12-16 probe): a verifier
        # swallowing CancelledError attested CONFIRMED after the budget
        # (and swallowed outer cancellation); the abandoned verdict is
        # discarded, timeout ends unknown, outer cancel propagates.
        verdict, evidence, correction = await bounded_await(
            verifier(envelope), timeout_seconds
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
