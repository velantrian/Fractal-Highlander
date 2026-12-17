"""Channel gateway skeleton: replaceable messenger adapters, fail-closed.

Local design only. No network, no accounts, no tokens. An adapter declares
what it would need; sending requires an ApprovalReceipt bound to the exact
channel, recipient and payload, mirroring core.gateway. Inbound messages
enter memory only as untrusted imports, never as owner-authoritative facts.

Hardened 2026-12-16 (adversarial probe): the happy path was honest, but a
duck-typed fake receipt queued mail, a real receipt replayed without
limit, inbound origin/promotion were freely mutable, the registry and
gateway state attested whatever mutation left behind, and dirty types
crashed instead of halting. Patterns mirror core.gateway: exact receipt
type, consume-on-use, revalidate-at-use, plain identifiers, bounds,
HALT instead of exceptions on the send path.

Hardened 2026-12-17 (planted-globals probe, HOLES=24/26): the module
consulted plain module globals directly, so planted registries,
helpers, secrets and classes attested an evil transport, a tokenless
telegram, an invented channel, invisible tag payloads, resealed
forged inbound/outbox entries, and a fake ApprovalReceipt queued
mail with no approval; hostile comparisons leaked
KeyboardInterrupt+secret. Internal code now consults only sealed
import-time copies/references (_SEALED_*), mirroring
core.model_policy / core.conversation_buffer. Planting the _SEALED_*
names themselves or mutating class methods is not distinguished by
this slice (same stated limit as the neighbouring modules).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import unicodedata
from dataclasses import dataclass, field
from types import MappingProxyType

from core.gateway import ApprovalReceipt, _plain
from core.text_utils import MC_VIRAMA_GLYPHS, strip_invisible_glyphs
from core.text_utils import _MC_VIRAMAS as _MC_VIRAMA_NATIVE_RANGES

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

_TRANSPORTS = frozenset({"bot_api", "webhook", "bridge", "imap_smtp", "local"})
_MAX_TEXT = 20000          # matches the approval-hash string bound
_MAX_OUTBOX = 1000
# Bidi overrides/isolates render a recipient or message as its opposite;
# surrogates cannot even encode. Ordinary text (newlines, ZWJ emoji)
# stays legal: this is message content, not an identifier.
_BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e"
                           "\u2066\u2067\u2068\u2069")
# The only registry-invisible glyphs with a rendering role in ordinary
# messenger text: ZWNJ/ZWJ join words and emoji sequences, VS15/VS16
# pick text/emoji presentation. Everything else the central registry
# (core.text_utils.strip_invisible_glyphs -- format/tag/private-use/
# noncharacter/blank/format-Mn/variation-selector glyphs, incl. the
# Zl/Zp line/paragraph separators that forged an extra message line)
# removes is a hidden-payload carrier here: tag-block text spelled
# instructions no reader saw, and invisible-only text attested a
# substantive message nobody can read (probed 2026-12-16). MC viramas keep the centre's
# free-text semantics: meaningful after a base from their own block,
# invisible payload after a foreign one.
_LEGIT_JOINERS = frozenset("\u200c\u200d\ufe0e\ufe0f")

# Per-process attestation secret for InboundMessage seals.
_INBOUND_SECRET = secrets.token_bytes(32)
# Per-process attestation secret for outbox entry seals (below).
_OUTBOX_SECRET = secrets.token_bytes(32)

# Sealed import-time copies/references (probe 2026-12-17): internal
# code consults only these, so planting the plain globals above
# (registries, bounds, helpers, secrets, imported modules/classes)
# neither attests a forgery nor leaks a hostile exception.
_SEALED_TRANSPORTS = frozenset(_TRANSPORTS)
_SEALED_MAX_TEXT = int(_MAX_TEXT)
_SEALED_MAX_OUTBOX = int(_MAX_OUTBOX)
_SEALED_BIDI_CONTROLS = frozenset(_BIDI_CONTROLS)
_SEALED_LEGIT_JOINERS = frozenset(_LEGIT_JOINERS)
_SEALED_MC_VIRAMAS = frozenset(_MC_VIRAMAS)
_SEALED_MC_VIRAMA_NATIVE_RANGES = MappingProxyType(
    dict(_MC_VIRAMA_NATIVE_RANGES))
_SEALED_INBOUND_SECRET = bytes(_INBOUND_SECRET)
_SEALED_OUTBOX_SECRET = bytes(_OUTBOX_SECRET)
_SEALED_PLAIN = _plain
_SEALED_STRIP_INVISIBLE = strip_invisible_glyphs
_SEALED_CATEGORY = unicodedata.category
_SEALED_HMAC_NEW = hmac.new
_SEALED_COMPARE_DIGEST = hmac.compare_digest
_SEALED_SHA256 = hashlib.sha256
_SEALED_JSON_DUMPS = json.dumps
_SEALED_TOKEN_BYTES = secrets.token_bytes
_SEALED_LOCK_FACTORY = threading.Lock
_SEALED_LOCK_TYPE = type(threading.Lock())
_SEALED_MAPPING_PROXY = MappingProxyType
_SEALED_APPROVAL_RECEIPT = ApprovalReceipt


def _text(v, name="text"):
    """Exact bounded message text, or raise. Never coerced."""
    if type(v) is not str or not v.strip() or len(v) > _SEALED_MAX_TEXT:
        raise ValueError(f"{name} invalid")
    # Cn (unassigned, incl. noncharacters) has no glyph at all: the
    # central strip registry leaves it, so it spelled a hidden payload
    # and attested a message nobody can read (probe 2026-12-17);
    # every other free-text surface already refuses Cn/Co.
    if any(_SEALED_CATEGORY(c) in ("Cs", "Cn") or c in _SEALED_BIDI_CONTROLS
           # Cc beyond tab/newline/CR is terminal/log payload (NUL,
           # ESC ANSI, BS/DEL overwrite), never messenger content.
           or (_SEALED_CATEGORY(c) == "Cc" and c not in "\t\n\r")
           for c in v):
        raise ValueError(f"{name} invisible")
    stripped = _SEALED_STRIP_INVISIBLE(v)
    if stripped != v:
        payload = {c for c in set(v)
                   if c not in _SEALED_LEGIT_JOINERS and c not in _SEALED_MC_VIRAMAS
                   and not _SEALED_STRIP_INVISIBLE(c)}
        if payload:
            raise ValueError(f"{name} invisible")
        prev = ""
        for c in v:
            native = _SEALED_MC_VIRAMA_NATIVE_RANGES.get(c)
            if native is not None and not (
                    prev and native[0] <= ord(prev) <= native[1]):
                raise ValueError(f"{name} invisible")
            prev = c
    # Joiner/presentation budget (probe 2026-12-16): each legit joiner
    # is invisible, so an unbounded run spelled a hidden payload in
    # ZWJ/ZWNJ bits or VS15/VS16 pairs, and 5000 combining marks on one
    # base (zalgo) attested text no reader can parse. Legit shapes are
    # narrow: a joiner joins two visible glyphs (family emoji, Persian
    # ZWNJ), VS15/VS16 follow a visible glyph (heart, rainbow flag is
    # VS16+ZWJ, the longest honest run), a base carries a handful of
    # marks (decomposed accents, keycap). Caps keep those and bound
    # the hidden capacity to at most one joiner per visible glyph.
    joiners = visible = joiner_run = mark_run = 0
    for i, c in enumerate(v):
        if c in _SEALED_LEGIT_JOINERS:
            joiners += 1
            joiner_run += 1
            mark_run = 0
            if joiner_run > 2:
                raise ValueError(f"{name} invisible")
            prev = v[i - 1] if i else ""
            nxt = v[i + 1] if i + 1 < len(v) else ""
            if not prev or prev.isspace():
                raise ValueError(f"{name} invisible")
            if c in "\u200c\u200d" and (not nxt or nxt.isspace()) \
                    and _SEALED_CATEGORY(prev) != "Mn":
                # ZWJ after a virama may end a word (Malayalam chillu);
                # any other dangling joiner joins nothing.
                raise ValueError(f"{name} invisible")
        elif _SEALED_CATEGORY(c).startswith("M"):
            mark_run += 1
            joiner_run = 0
            if mark_run > 8 or i == 0:
                raise ValueError(f"{name} invisible")
        else:
            joiner_run = mark_run = 0
            if not c.isspace():
                visible += 1
    if joiners > max(4, visible):
        raise ValueError(f"{name} invisible")
    # Visible base: joiners/presentation alone (or blank/format glyphs
    # the registry strips) are not a message. Punctuation and emoji
    # are visible and stay legal.
    if not stripped.strip():
        raise ValueError(f"{name} invisible")
    return v


_SEALED_TEXT = _text


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    transport: str          # bot_api | webhook | bridge | imap_smtp | local
    needs_account: bool
    needs_token: bool
    needs_public_endpoint: bool
    notes: str = ""

    def _validate(self):
        # Frozen is not proof: object.__setattr__ retargets a spec after
        # creation, so registry lookups revalidate before attesting what
        # a channel needs (a mutated needs_token=False would otherwise
        # declare a token channel tokenless).
        _SEALED_PLAIN(self.name, "channel", 64)
        if type(self.transport) is not str \
                or self.transport not in _SEALED_TRANSPORTS:
            raise ValueError("transport invalid")
        for flag in (self.needs_account, self.needs_token,
                     self.needs_public_endpoint):
            if type(flag) is not bool:
                raise ValueError("channel flags must be bool")
        # Notes are attested description, returned by enable(): the old
        # Cc/Cf/Cs check let Zl/Zp forge a log line and blank/filler/
        # private-use/unassigned glyphs twin the honest spelling
        # (probe 2026-12-17). Mirror the other surfaces: no dirty
        # categories, no non-ASCII Zs space twin, nothing the central
        # invisible registry strips.
        if type(self.notes) is not str or len(self.notes) > 500 \
                or any(_SEALED_CATEGORY(c)
                       in ("Cc", "Cf", "Cs", "Cn", "Co", "Zl", "Zp")
                       or (_SEALED_CATEGORY(c) == "Zs" and c != " ")
                       for c in self.notes) \
                or any(c not in _SEALED_LEGIT_JOINERS
                       and not _SEALED_STRIP_INVISIBLE(c)
                       for c in set(self.notes)):
            raise ValueError("notes invalid")

    def __post_init__(self):
        _SEALED_CHANNEL_SPEC_VALIDATE(self)


_SEALED_CHANNEL_SPEC = ChannelSpec
_SEALED_CHANNEL_SPEC_VALIDATE = ChannelSpec._validate


_CHANNELS: dict[str, ChannelSpec] = {
    "telegram": ChannelSpec("telegram", "bot_api", True, True, False,
                            "BotFather bot; long polling works without public URL"),
    "whatsapp": ChannelSpec("whatsapp", "bot_api", True, True, True,
                            "Meta Cloud API; business number, webhook, templates"),
    "discord": ChannelSpec("discord", "bot_api", True, True, False,
                           "Bot token, gateway websocket, intents"),
    "slack": ChannelSpec("slack", "bot_api", True, True, False,
                         "Slack app, Socket Mode avoids public URL"),
    "signal": ChannelSpec("signal", "bridge", True, False, False,
                          "signal-cli linked device; number registration"),
    "matrix": ChannelSpec("matrix", "bot_api", True, True, False,
                          "Homeserver account, access token, E2EE optional"),
    "email": ChannelSpec("email", "imap_smtp", True, True, False,
                         "IMAP/SMTP app password or OAuth"),
    "irc": ChannelSpec("irc", "bot_api", False, False, False,
                       "Nick on a network, no token by default"),
    "xmpp": ChannelSpec("xmpp", "bot_api", True, True, False,
                        "JID account on a server"),
    "local_file": ChannelSpec("local_file", "local", False, False, False,
                              "Sandbox drop-folder; test double, no external send"),
}

# Read-only view: an invented or swapped channel must not become
# enableable by mutating the registry dict.
CHANNELS = MappingProxyType(_CHANNELS)

# Canonical field tuples captured at declaration. Shape checks alone
# attested a mutated spec (object.__setattr__ needs_token=False /
# transport="local" on telegram enabled as tokenless, probed
# 2026-12-16): _spec_for now compares against these exact values, so
# neither mutation nor a swapped-in fresh spec is honoured.
_CANONICAL: dict[str, tuple] = {
    name: (spec.transport, spec.needs_account, spec.needs_token,
           spec.needs_public_endpoint, spec.notes)
    for name, spec in _CHANNELS.items()
}


_SEALED_CHANNELS = MappingProxyType(dict(_CHANNELS))
_SEALED_CANONICAL = MappingProxyType(
    {name: tuple(fields) for name, fields in _CANONICAL.items()})


def _spec_for(channel) -> ChannelSpec:
    """Registry spec for an exact channel name, revalidated, or raise.
    The error never echoes the input (a 100k secret-shaped name used to
    land verbatim in the exception)."""
    if type(channel) is not str or channel not in _SEALED_CHANNELS:
        raise ValueError("unknown channel")
    spec = _SEALED_CHANNELS[channel]
    if type(spec) is not _SEALED_CHANNEL_SPEC or spec.name != channel:
        raise ValueError("channel registry invalid")
    _SEALED_CHANNEL_SPEC_VALIDATE(spec)
    if (spec.transport, spec.needs_account, spec.needs_token,
            spec.needs_public_endpoint, spec.notes) != _SEALED_CANONICAL[channel]:
        raise ValueError("channel registry invalid")
    return spec


_SEALED_SPEC_FOR = _spec_for


def _inbound_field(name: str) -> property:
    """Validating read access to one InboundMessage backing field."""
    def getter(self):
        _SEALED_INBOUND_VALIDATE(self)
        return getattr(self, "_" + name)
    return property(getter)


@dataclass(frozen=True, init=False)
class InboundMessage:
    # Storage is private (_channel/_sender/_text); the public names
    # are setterless properties that revalidate the seal at read.
    # Plain frozen fields let object.__setattr__(msg, "sender",
    # "velan-owner") read back forged -- direct access, repr and
    # asdict all attested it, a bare object.__new__ read as a
    # message, and no production consumer calls _validate() before
    # reading (probed 2026-12-16). Declaring each property as the
    # dataclass field default keeps the field names channel/sender/
    # text, so the generated eq/hash/repr and asdict/replace keep
    # their honest shapes while every one of them reads through the
    # validating property and fails closed on a tampered object.
    # The hand-written constructor below is the only writer.
    channel: str = _inbound_field("channel")  # type: ignore[assignment]
    sender: str = _inbound_field("sender")  # type: ignore[assignment]
    text: str = _inbound_field("text")  # type: ignore[assignment]
    # Origin is not stored state: arrival attests exactly one thing
    # (untrusted, not promoted), so it is a constant property below.
    # Pinning a stored field only at construction left
    # object.__setattr__(msg, "origin_class", "owner") /
    # promotion_authorized=True readable by every downstream
    # consumer, and no use-site revalidated it (probed 2026-12-16).
    # The hand-written constructor still refuses a forged origin
    # argument, and the setterless property refuses mutation itself.
    def __init__(self, channel: str, sender: str, text: str,
                 origin_class: str = "untrusted",
                 promotion_authorized: bool = False):
        # Anything but the pinned arrival values is a forgery,
        # including truthy "false" and str subclasses.
        if type(origin_class) is not str or origin_class != "untrusted" \
                or promotion_authorized is not False:
            raise ValueError("inbound origin invalid")
        object.__setattr__(self, "_channel", channel)
        object.__setattr__(self, "_sender", sender)
        object.__setattr__(self, "_text", text)
        _SEALED_INBOUND_VALIDATE_SHAPE(self)
        object.__setattr__(self, "_seal", _SEALED_INBOUND_COMPUTE_SEAL(self))

    @property
    def origin_class(self) -> str:  # never owner-authoritative
        return "untrusted"

    @property
    def promotion_authorized(self) -> bool:
        return False

    def _compute_seal(self) -> str:
        # Keyed attestation, as ApprovalReceipt/GateResult: a bare
        # sha256 let anyone rewrite sender/text and reseal with the
        # public algorithm, and _validate() attested the forgery
        # (probe 2026-12-16). The per-process secret never leaves the
        # module; domain-separated so no other seal verifies here.
        # Raw backing fields, never the public properties: those
        # revalidate, which is exactly what is being computed here.
        raw = _SEALED_JSON_DUMPS([self._channel, self._sender, self._text],
                         ensure_ascii=False, separators=(",", ":"))
        return _SEALED_HMAC_NEW(_SEALED_INBOUND_SECRET,
                        ("inbound-message:" + raw).encode("utf-8"),
                        _SEALED_SHA256).hexdigest()

    def _validate_shape(self):
        _SEALED_SPEC_FOR(self._channel)
        _SEALED_PLAIN(self._sender, "sender")
        _SEALED_TEXT(self._text)

    def _validate(self):
        # Frozen is not tamper-proof against object.__setattr__:
        # rewriting sender/text after receive() (impersonating the
        # owner, swapping the payload) breaks the seal and is
        # refused here, never honoured. Origin needs no check: it
        # is not stored state and cannot read as anything else.
        try:
            _SEALED_INBOUND_VALIDATE_SHAPE(self)
            seal = _SEALED_INBOUND_COMPUTE_SEAL(self)
        except (AttributeError, TypeError):
            raise ValueError("inbound message forged") from None
        stored = getattr(self, "_seal", None)
        if type(stored) is not str or not _SEALED_COMPARE_DIGEST(stored, seal):
            raise ValueError("inbound message tampered after creation")


_SEALED_INBOUND_MESSAGE = InboundMessage
_SEALED_INBOUND_VALIDATE = InboundMessage._validate
_SEALED_INBOUND_VALIDATE_SHAPE = InboundMessage._validate_shape
_SEALED_INBOUND_COMPUTE_SEAL = InboundMessage._compute_seal


@dataclass
class ChannelGateway:
    """Registry of declared channels; sending is HALT without approval."""

    # Not constructor parameters: a gateway must not be born with a
    # forged enabled set or a fabricated outbox history.
    enabled: set[str] = field(default_factory=set, init=False)
    outbox: list = field(default_factory=list, init=False)  # local only
    # Parallel HMAC seals for outbox entries, bound to this gateway's
    # nonce and each entry's index. Shape-only revalidation attested
    # a directly appended, never-approved entry as queued history,
    # and re-running _plain/_text over every queued message made
    # each send/enable rescan the whole outbox in Python: at the
    # 1000-entry cap with max-size texts one HALT took ~9.4s
    # (probed 2026-12-16). A seal is minted only in send(), after
    # validation and receipt consumption, so verifying it (C-speed
    # hashing) attests both approval and the earlier full checks;
    # an appended, swapped, reordered or rewritten entry has no
    # matching seal and halts. Truncating both lists together can
    # still shorten history -- no in-object anchor can prevent
    # that, and it forges nothing.
    _outbox_nonce: bytes = field(
        default_factory=lambda: _SEALED_TOKEN_BYTES(16),
        init=False, repr=False, compare=False)
    _outbox_seals: list = field(
        default_factory=list, init=False, repr=False, compare=False)
    # One lock around the whole send sequence (validate state ->
    # cap-check -> consume receipt -> append entry+seal) and around
    # enable's validate+add. Without it parallel sends all passed
    # the 1000-entry cap check before any appended, and append/seal
    # interleaved so seals no longer matched their entries (probed
    # 2026-12-16). Not a constructor parameter and never honoured
    # forged: _require_lock refuses anything but a real lock, so a
    # swapped-in fake context manager cannot fake mutual exclusion.
    _send_lock: threading.Lock = field(
        default_factory=_SEALED_LOCK_FACTORY,
        init=False, repr=False, compare=False)

    def _require_lock(self) -> threading.Lock:
        lock = getattr(self, "_send_lock", None)
        if type(lock) is not _SEALED_LOCK_TYPE:
            raise ValueError("gateway state invalid")
        return lock

    def _seal_entry(self, index, channel, to, text) -> str:
        mac = _SEALED_HMAC_NEW(_SEALED_OUTBOX_SECRET, b"outbox-entry:", _SEALED_SHA256)
        for part in (self._outbox_nonce, index.to_bytes(8, "big"),
                     channel.encode("utf-8"), to.encode("utf-8"),
                     text.encode("utf-8")):
            mac.update(len(part).to_bytes(8, "big"))
            mac.update(part)
        return mac.hexdigest()

    def _validate_state(self):
        """Revalidate mutable state at use. A string enabled set used to
        substring-match ("tele" in "telegram") and queue a channel
        that does not exist; None state crashed instead of halting."""
        if type(getattr(self, "enabled", None)) is not set \
                or type(getattr(self, "outbox", None)) is not list \
                or type(getattr(self, "_outbox_seals", None)) is not list \
                or type(getattr(self, "_send_lock", None)) \
                is not _SEALED_LOCK_TYPE \
                or type(getattr(self, "_outbox_nonce", None)) is not bytes \
                or len(self._outbox_nonce) != 16 \
                or len(self._outbox_seals) != len(self.outbox):
            raise ValueError("gateway state invalid")
        if len(self.outbox) > _SEALED_MAX_OUTBOX:
            raise ValueError("outbox over bound")
        for channel in self.enabled:
            _SEALED_SPEC_FOR(channel)
        for index, entry in enumerate(self.outbox):
            # Exact-str keys, checked by iteration before any hashing:
            # set(entry) hashed caller keys, so an armed str-subclass
            # key raised KeyboardInterrupt(secret) verbatim out of
            # send() (breaking its HALT contract) and enable(), and a
            # benign subclass key attested as the honest spelling
            # (probe 2026-12-17). Iterating the proxy calls no caller
            # code; once keys are exact strs, lookups below are safe.
            if type(entry) is not _SEALED_MAPPING_PROXY:
                raise ValueError("outbox entry invalid")
            keys = list(entry)
            if len(keys) != 3 or any(type(k) is not str for k in keys) \
                    or set(keys) != {"channel", "to", "text"}:
                raise ValueError("outbox entry invalid")
            channel, to, text = entry["channel"], entry["to"], entry["text"]
            # Cheap exact bounds before hashing, so a forged giant
            # entry is refused without hashing it first.
            if type(to) is not str or not to or len(to) > 200 \
                    or type(text) is not str or not text \
                    or len(text) > _SEALED_MAX_TEXT:
                raise ValueError("outbox entry invalid")
            _SEALED_SPEC_FOR(channel)
            seal = self._outbox_seals[index]
            try:
                expected = _SEALED_GW_SEAL_ENTRY(self, index, channel, to, text)
            except UnicodeEncodeError:
                raise ValueError("outbox entry invalid") from None
            if type(seal) is not str \
                    or not _SEALED_COMPARE_DIGEST(seal, expected):
                raise ValueError("outbox entry unattested")

    def enable(self, channel: str) -> ChannelSpec:
        _SEALED_SPEC_FOR(channel)
        # Same lock as send: enabled must not change between a
        # send's state validation and its enabled/cap checks.
        with _SEALED_GW_REQUIRE_LOCK(self):
            try:
                _SEALED_GW_VALIDATE_STATE(self)
            except (RuntimeError, IndexError, KeyError):
                # Direct concurrent mutation of enabled/outbox/seals
                # mid-validation is invalid state, not a crash type
                # callers must know about.
                raise ValueError("gateway state invalid") from None
            self.enabled.add(channel)
        # A copy, never the registry object: object.__setattr__ on the
        # returned spec poisoned the shared registry entry, so every
        # later enable() attested the attacker's notes/flags (or the
        # canonical check bricked the channel) (probe 2026-12-16).
        return _SEALED_CHANNEL_SPEC(channel, *_SEALED_CANONICAL[channel])

    def send(self, channel: str, to: str, text: str,
             receipt: ApprovalReceipt | None = None,
             session_id: str = "") -> dict:
        # The lock spans validate + cap-check + consume + append
        # entry/seal as one atomic sequence: a parallel send can
        # neither slip past the cap on a stale length nor interleave
        # its append between this entry and its seal. A missing or
        # forged lock (bare object.__new__, swapped state) halts.
        try:
            lock = _SEALED_GW_REQUIRE_LOCK(self)
        except ValueError:
            return {"status": "HALT", "reason": "invalid_request"}
        with lock:
            return _SEALED_GW_SEND_LOCKED(self, channel, to, text, receipt, session_id)

    def _send_locked(self, channel, to, text, receipt, session_id) -> dict:
        try:
            _SEALED_GW_VALIDATE_STATE(self)
            _SEALED_SPEC_FOR(channel)
            _SEALED_PLAIN(to, "recipient")
            _SEALED_TEXT(text)
        except Exception:
            # HALT, never an exception, on the send path: direct
            # concurrent mutation mid-validation raises RuntimeError/
            # IndexError/KeyError, which used to escape send()
            # (probe 2026-12-17). Hostile caller objects are refused
            # by exact-type checks before their code can run, so a
            # BaseException here is genuine and still propagates.
            return {"status": "HALT", "reason": "invalid_request"}
        if channel not in self.enabled:
            return {"status": "HALT", "reason": "channel_not_enabled"}
        if len(self.outbox) >= _SEALED_MAX_OUTBOX:
            return {"status": "HALT", "reason": "outbox_full"}
        # Exact type: a duck-typed object whose valid_for returns True
        # (or truthy "false", or raises with a secret in the message)
        # is not an approval. Consume: one approval, one send -- a
        # receipt used to replay into the outbox without limit.
        # Instance-dict shadowing: object.__setattr__(receipt,
        # "consume", lambda *a: True) on a real but unissued (or
        # issued-for-other-payload) receipt queued mail and replayed
        # without limit (probe 2026-12-16). Refuse a shadowed receipt
        # outright and call consume unbound, so the class method --
        # with its registry/attestation checks -- is the only path.
        # Exact dict, shadow checked by iteration: a swapped-in dict
        # subclass raised SystemExit(secret) from __contains__ out of
        # send(), and a hostile key colliding with "consume" could
        # raise from __eq__ during `in` (probe 2026-12-17).
        receipt_dict = getattr(receipt, "__dict__", None) \
            if type(receipt) is _SEALED_APPROVAL_RECEIPT else None
        if type(receipt_dict) is not dict or any(
                type(k) is str and k == "consume" for k in receipt_dict):
            return {"status": "HALT", "reason": "approval_required"}
        payload = {"channel": channel, "to": to, "text": text}
        try:
            approved = _SEALED_APPROVAL_RECEIPT.consume(
                receipt, "send_external", payload, session_id)
        except Exception:
            return {"status": "HALT", "reason": "approval_required"}
        if approved is not True:
            return {"status": "HALT", "reason": "approval_required"}
        # Local skeleton: record only, no network transport is wired.
        # Immutable entry: the queued recipient cannot be rewritten
        # after approval. The seal attests this exact entry at this
        # index in this gateway; see _validate_state.
        self.outbox.append(_SEALED_MAPPING_PROXY(payload))
        self._outbox_seals.append(
            _SEALED_GW_SEAL_ENTRY(self, len(self.outbox) - 1, channel, to, text))
        return {"status": "QUEUED_LOCAL", "channel": channel}

    def receive(self, channel: str, sender: str, text: str) -> InboundMessage:
        # InboundMessage validates channel/sender/text and pins origin
        # to untrusted; dirty input raises without echoing it.
        return _SEALED_INBOUND_MESSAGE(channel=channel, sender=sender, text=text)


_SEALED_GW_REQUIRE_LOCK = ChannelGateway._require_lock
_SEALED_GW_SEAL_ENTRY = ChannelGateway._seal_entry
_SEALED_GW_VALIDATE_STATE = ChannelGateway._validate_state
_SEALED_GW_SEND_LOCKED = ChannelGateway._send_locked
