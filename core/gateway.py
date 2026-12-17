"""Highlander Gateway contract — ideas adapted from OpenClaw 2 (MIT).

No OpenClaw code copied. Concepts reimplemented under Highlander contracts:
exact approval receipts, SecretRef (model never sees value), model policy,
skill manifest with provenance/tests, sandbox ON by default (fail-closed,
unlike OpenClaw default), session branches. Foundation remains memory,
essence, provenance, verifier, Observer, permission boundaries.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import threading
import time
import unicodedata
import uuid
import weakref
from dataclasses import dataclass, field

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES, IDENTIFIER_SEPARATOR_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)

__all__ = [
    "ApprovalReceipt", "SecretRef", "ModelPolicy", "SkillManifest",
    "SandboxPolicy", "Session", "Gateway",
]


def _safe_item(mapping, key):
    """(found, value) for an exact dict, hostile-key proof.

    A mutated dict can carry a foreign key whose __hash__ collides
    with the lookup key and whose __eq__ raises
    KeyboardInterrupt/SystemExit(secret) or attests equality:
    ``key in sessions`` / ``sessions[key]`` then leaked verbatim
    through the fail-closed path (probe 2026-12-17, 16/19).
    Sync lookup, no await point: a BaseException here is the
    descriptor, never a genuine cancellation. Callers check
    ``type(mapping) is dict`` first.
    """
    try:
        return True, mapping[key]
    except KeyError:
        return False, None
    except BaseException:  # noqa: BLE001 - hostile __eq__/__hash__
        return False, None


def _has_stored_fields(obj, names) -> bool:
    """Stored-field presence without consulting foreign keys.

    ``names <= stored.keys()`` compares a planted hostile key
    (hash-colliding with a field name) via its __eq__; collecting
    only exact-str keys compares str/str only.
    """
    stored = getattr(obj, "__dict__", None)
    if type(stored) is not dict:
        return False
    return names <= {k for k in stored if type(k) is str}


def _exact_str_eq(value, expected: str) -> bool:
    """Equality a hostile __eq__ cannot forge or weaponise."""
    return type(value) is str and hmac.compare_digest(value, expected)

# Blank glyphs that render as nothing but mint a parallel identity beside
# the visible spelling (same set as derived_graph / recall_telemetry).
# Egyptian full/half blank + null notehead render as nothing too
# (probed 2026-12-16: "owner"+blank twinned, blank alone attested).
_INVISIBLE_BLANKS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Mc viramas / musical stems render as nothing after a base letter.
# Refuse them explicitly: relying on is_mixed_script_identifier saved
# identity only while the virama's script differed from the word's.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_DIRTY_CATEGORIES = {"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp", "Mn", "Me"}
# Path/bracket/box look-alikes and colon twins render as the ASCII
# delimiters exact checks split on (probed 2026-12-16: 226/228 branch
# twins accepted, "tool"+U+2236+"exec"+U+2236+"OK" forged the
# gateway-only journal attestation). Honest ASCII punctuation
# (feature/x, openai/gpt-5, model:free) is exact and stays legal.
_LABEL_TWINS = (IDENTIFIER_PATH_BRACKET_LOOKALIKES
                | MODEL_SEPARATOR_BOX_LOOKALIKES
                | IDENTIFIER_COLON_LOOKALIKES
                # Dash/underscore/apostrophe twins (central registry):
                # "gpt<U+2010>5" minted a parallel model beside
                # "gpt-5" (2026-12-16 probe).
                | IDENTIFIER_SEPARATOR_LOOKALIKES
                # Pipe/backslash twins (central registry): "exec<U+2216>admin"
                # and "a<U+00A6>b" minted parallel identities beside the
                # ASCII-delimited spellings (2026-12-16 probe).
                | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES)


def _plain(v, name, maxlen=200):
    """Exact plain label, or raise. Never cleaned into the identity it
    imitates: padding, NFKC twins, invisible/private-use/noncharacter
    glyphs, combining-mark twins and per-word mixed confusable scripts
    (Cyrillic е in "еxec") are refused, not folded."""
    if type(v) is not str or not v or len(v) > maxlen:
        raise ValueError(f"{name} invalid")
    # Double space twins a label ("gpt  5" beside "gpt 5" bypassed a
    # cooldown on the honest spelling); single space stays legal.
    if v != v.strip() or not v.strip() or "  " in v:
        raise ValueError(f"{name} padding")
    if v.isascii():
        # Fast path: ASCII twins are only controls/DEL; mixed confusable
        # scripts and invisible glyphs are non-ASCII by definition.
        if any(ord(c) < 32 or ord(c) == 127 for c in v):
            raise ValueError(f"{name} invisible")
        if not any(c.isalnum() for c in v):
            raise ValueError(f"{name} has no visible identity")
        return v
    if unicodedata.normalize("NFKC", v) != v:
        raise ValueError(f"{name} twin")
    # Non-ASCII Zs (Ogham space U+1680 survives NFKC) is a blank twin of
    # the ASCII space separator; punctuation-only labels ("///", "...")
    # attest an identity nobody can read back.
    if any(unicodedata.category(c) in _DIRTY_CATEGORIES
           or (unicodedata.category(c) == "Zs" and c != " ")
           or c in _INVISIBLE_BLANKS or c in _MC_VIRAMAS
           or c in _LABEL_TWINS for c in v) \
            or has_identifier_dot_lookalike(v) \
            or has_non_ascii_decimal_digit(v):
        raise ValueError(f"{name} invisible")
    if not any(unicodedata.category(c)[0] in "LN" for c in v):
        raise ValueError(f"{name} has no visible identity")
    if any(is_mixed_script_identifier(word) for word in v.split()):
        raise ValueError(f"{name} mixed script")
    return v


def _finite_number(v, name):
    """Exact int/float (bool is not a number here), finite, as float.
    NaN made every comparison False: a NaN budget never halted and a
    NaN charge poisoned spent_usd so the budget gate stayed open."""
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    return float(v)


def _now(now):
    return time.time() if now is None else _finite_number(now, "now")


def _canonical_args(args) -> str:
    """Canonical JSON for the approval hash, exact types only.

    Plain json.dumps collided distinct approvals: tuple (1,2) hashed as
    list [1,2], int key 1 as string key "1", NaN as a bare NaN token.
    A receipt for one argument shape must never validate another.
    Bounded depth/nodes/string size so hashing cannot be a DoS sink.
    """
    nodes = 0

    def check(value, depth):
        nonlocal nodes
        nodes += 1
        if nodes > 1000 or depth > 10:
            raise ValueError("args too large")
        if value is None or type(value) is bool:
            return
        if type(value) is int:
            return
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError("args must be finite")
            return
        if type(value) is str:
            if len(value) > 20000:
                raise ValueError("args string too large")
            return
        if type(value) is list:
            for item in value:
                check(item, depth + 1)
            return
        if type(value) is dict:
            for key, item in value.items():
                if type(key) is not str or len(key) > 200:
                    raise ValueError("args keys must be short strings")
                check(item, depth + 1)
            return
        raise ValueError("args must be plain JSON values")

    if type(args) is not dict:
        raise ValueError("args must be a dict")
    check(args, 0)
    return json.dumps(args, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def _args_hash(args) -> str:
    return hashlib.sha256(_canonical_args(args).encode("utf-8")).hexdigest()


# ApprovalReceipt attestation (probe 2026-12-16): a receipt was an
# unauthenticated value -- copy.copy before consume, dataclasses.
# replace(used=False) after consume, and a direct constructor with
# the computable sha256 args hash each attested a one-time approval
# again. Same mint/seal pattern as access_gate.GateResult /
# erasure_recovery.ErasureReport: only issue() mints a content-bound
# attestation under a per-process secret (receipts are transient,
# never persisted, so they do not survive a restart by design).
# Content attestation alone cannot stop a clone -- a copy carries
# identical content and attestation -- so issue() also registers the
# exact object identity, and the registry (not the mutable used/
# revoked fields) is the authority on spent/revoked: a clone, a
# replace, a direct construction, an unpickled copy, or the original
# with used/revoked flipped back via object.__setattr__ all fail
# closed in valid_for/consume. Entries die with the issued object
# (weakref), so the registry holds only live receipts.
_RECEIPT_SECRET = secrets.token_bytes(32)
_RECEIPT_REGISTRY = {}  # id(receipt) -> (weakref to receipt, state dict)
# Keyed by object identity, not receipt_id: tampering receipt_id,
# revoking, then reverting must not lose the revocation.
_RECEIPT_LOCK = threading.RLock()


def _registry_entry(key):
    """Validated (weakref, state) registry entry, or None.

    A planted hostile key (hash == id(receipt), __eq__ raising
    KeyboardInterrupt(secret)) leaked through ``registry.get`` and
    a hostile state ``spent`` __bool__ leaked through valid_for
    (probe 2026-12-17). Shape is exact: tuple, real weakref,
    exact dict, exact bool flags, exact str receipt_id.
    """
    if type(_RECEIPT_REGISTRY) is not dict:
        return None
    found, entry = _safe_item(_RECEIPT_REGISTRY, key)
    if not found or type(entry) is not tuple or len(entry) != 2 \
            or type(entry[0]) is not weakref.ReferenceType \
            or type(entry[1]) is not dict:
        return None
    state = entry[1]
    spent_found, spent = _safe_item(state, "spent")
    revoked_found, revoked = _safe_item(state, "revoked")
    rid_found, rid = _safe_item(state, "receipt_id")
    if not (spent_found and revoked_found and rid_found) \
            or type(spent) is not bool or type(revoked) is not bool \
            or type(rid) is not str:
        return None
    return entry


def _mint_receipt_attestation(seal: str) -> str:
    # Domain-separated so an attestation minted for another type
    # never verifies as an ApprovalReceipt.
    return hmac.new(_RECEIPT_SECRET,
                    ("approval-receipt:" + seal).encode("utf-8"),
                    hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class ApprovalReceipt:
    operation: str
    args_hash: str
    session_id: str
    approver: str
    expires_at: float
    receipt_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    revoked: bool = False
    used: bool = False
    # Minted by issue() only; excluded from eq/hash/repr so the
    # honest value semantics of the public fields are unchanged.
    _attestation: str | None = field(default=None, repr=False,
                                     compare=False)

    def _validate(self):
        # Direct construction is validated too: a hand-built receipt with
        # expires_at=inf or a forged hash shape is not an approval.
        # Frozen is not a proof either: object.__setattr__ retargets a
        # receipt after issue, so valid_for revalidates every field --
        # a mutated expires_at=inf used to stay valid forever, a string
        # expiry crashed the check, and a mutated invisible approver
        # still attested an approval nobody readable gave. An
        # object.__new__ shell has no stored fields at all (class-level
        # defaults would otherwise attest used=False/revoked=False):
        # missing stored fields are invalid, never AttributeError.
        if not _has_stored_fields(self, {
                "operation", "args_hash", "session_id", "approver",
                "expires_at", "receipt_id", "revoked", "used"}):
            raise ValueError("receipt fields missing")
        _plain(self.operation, "operation")
        _plain(self.session_id, "session")
        _plain(self.approver, "approver")
        _plain(self.receipt_id, "receipt", 64)
        if type(self.args_hash) is not str or len(self.args_hash) != 64 \
                or any(c not in "0123456789abcdef" for c in self.args_hash):
            raise ValueError("args_hash invalid")
        _finite_number(self.expires_at, "expires_at")
        if type(self.revoked) is not bool or type(self.used) is not bool:
            raise ValueError("receipt flags must be bool")

    @staticmethod
    def _seal_for(operation, args_hash, session_id, approver,
                  expires_at, receipt_id) -> str:
        raw = json.dumps(
            [operation, args_hash, session_id, approver, expires_at,
             receipt_id], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _compute_seal(self) -> str:
        return self._seal_for(self.operation, self.args_hash,
                              self.session_id, self.approver,
                              self.expires_at, self.receipt_id)

    def __post_init__(self):
        self._validate()
        # Tamper seal over the immutable fields, as GateResult: a
        # field swapped after construction (object.__setattr__)
        # breaks the seal. Attestation is not required here -- a
        # direct construction is an inert value that valid_for/
        # consume refuse, not a construction-time crash.
        seal = self._compute_seal()
        stored_seal = getattr(self, "_seal", None)
        # Exact-str compare: a hostile _seal __eq__ attested the
        # seal or leaked BaseException(secret) (probe 2026-12-17).
        if stored_seal is not None \
                and not _exact_str_eq(stored_seal, seal):
            raise ValueError("receipt tampered after creation")
        object.__setattr__(self, "_seal", seal)

    @classmethod
    def issue(cls, operation, args: dict, session_id, approver,
              ttl_s=300, now=None):
        if cls is not ApprovalReceipt:
            # check_tool/channel already require the exact type; a
            # subclass mint could never be honoured honestly.
            raise TypeError("receipt must be issued as ApprovalReceipt")
        issued = _now(now)
        ttl = min(max(_finite_number(ttl_s, "ttl_s"), 1.0), 3600.0)
        operation = _plain(operation, "operation")
        digest = _args_hash(args)
        session_id = _plain(session_id, "session")
        approver = _plain(approver, "approver")
        expires_at = issued + ttl
        receipt_id = uuid.uuid4().hex
        seal = cls._seal_for(operation, digest, session_id, approver,
                             expires_at, receipt_id)
        receipt = cls(operation, digest, session_id, approver,
                      expires_at, receipt_id, False, False,
                      _mint_receipt_attestation(seal))
        state = {"spent": False, "revoked": False,
                 "receipt_id": receipt_id}

        def _forget(_ref, key=id(receipt)):
            with _RECEIPT_LOCK:
                entry = _registry_entry(key)
                if entry is not None and entry[0] is _ref:
                    try:
                        del _RECEIPT_REGISTRY[key]
                    except BaseException:  # noqa: BLE001 - hostile key
                        pass

        with _RECEIPT_LOCK:
            try:
                _RECEIPT_REGISTRY[id(receipt)] = (
                    weakref.ref(receipt, _forget), state)
            except BaseException:  # noqa: BLE001 - hostile planted key
                raise ValueError(
                    "receipt registry unavailable") from None
        return receipt

    def _attested_state(self):
        """Registry state iff this exact object was minted by issue()
        and its immutable fields are untampered; else None."""
        if type(self) is not ApprovalReceipt:
            return None
        try:
            self._validate()
            seal = self._compute_seal()
        except (ValueError, TypeError, AttributeError):
            return None
        if not _exact_str_eq(getattr(self, "_seal", None), seal):
            return None
        attestation = getattr(self, "_attestation", None)
        if type(attestation) is not str or not hmac.compare_digest(
                attestation, _mint_receipt_attestation(seal)):
            return None
        with _RECEIPT_LOCK:
            entry = _registry_entry(id(self))
            if entry is None or entry[0]() is not self \
                    or not _exact_str_eq(entry[1]["receipt_id"],
                                         self.receipt_id):
                return None
            return entry[1]

    def _matches(self, operation, args, session_id, now):
        """Registry state iff attested, unspent in the fields, unexpired
        and bound to exactly this operation/args/session; else None.
        Caller checks the registry spent/revoked authority."""
        state = self._attested_state()
        if state is None or self.revoked or self.used:
            return None
        try:
            moment = _now(now)
            _plain(operation, "operation")
            _plain(session_id, "session")
            digest = _args_hash(args)
        except (ValueError, TypeError, AttributeError):
            return None
        if moment <= self.expires_at \
                and operation == self.operation \
                and hmac.compare_digest(digest, self.args_hash) \
                and session_id == self.session_id:
            return state
        return None

    def valid_for(self, operation, args, session_id, now=None):
        with _RECEIPT_LOCK:
            state = self._matches(operation, args, session_id, now)
            if state is None:
                return False
            spent_found, spent = _safe_item(state, "spent")
            revoked_found, revoked = _safe_item(state, "revoked")
            return spent_found and revoked_found \
                and spent is False and revoked is False

    def revoke(self):
        object.__setattr__(self, "revoked", True)
        # Identity lookup, not _attested_state: revoking a receipt
        # whose fields are currently tampered must still land in the
        # registry, so reverting the tamper cannot revive it.
        with _RECEIPT_LOCK:
            entry = _registry_entry(id(self))
            if entry is not None and entry[0]() is self:
                try:
                    entry[1]["revoked"] = True
                except BaseException:  # noqa: BLE001 - hostile key;
                    pass  # entry then fails _registry_entry, fail closed

    def consume(self, operation, args, session_id, now=None):
        # Check-and-mark under the lock: two threads (or a clone racing
        # the original) cannot both spend the one approval.
        with _RECEIPT_LOCK:
            state = self._matches(operation, args, session_id, now)
            if state is None:
                return False
            spent_found, spent = _safe_item(state, "spent")
            revoked_found, revoked = _safe_item(state, "revoked")
            if not (spent_found and revoked_found) \
                    or spent is not False or revoked is not False:
                return False
            try:
                state["spent"] = True
            except BaseException:  # noqa: BLE001 - hostile key
                return False
            object.__setattr__(self, "used", True)
            return True


# Visual-twin identity for model names / hosts (same registries as
# Observer/access_gate/config/provenance/settlement): casefold alone
# let "l1" beside "I1", "O0"/"00", all-Cyrillic "асе" beside Latin
# "ace" and "log1"/"logl" attest as two models in one allow list --
# and a cooldown on the honest spelling did not bind its twin, so
# choose() returned the twin (probed 2026-12-16). Upper twins fold
# before casefold so В/B, Н/H, Т/T, Η/H, Μ/M, Ν/N, Ζ/Z survive.
# S/5, Z/2, B/8, rn/m, cl/d stay distinct; a single twin-shaped
# model/host stays valid, stored spellings stay verbatim.
_IDENTITY_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_IDENTITY_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_IDENTITY_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_IDENTITY_SKELETON_UPPER)) \
        .translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _plain_host(v):
    host = _plain(v, "host", 253).lower()
    # A host is a hostname, not a URL: scheme/port/path/userinfo spellings
    # would never match a real host exactly yet read as if approved.
    if any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-." for c in host) \
            or host.startswith((".", "-")) or host.endswith((".", "-")) \
            or ".." in host \
            or any(label.startswith("-") or label.endswith("-")
                   for label in host.split(".")):
        raise ValueError("host invalid")
    return host


@dataclass(frozen=True)
class SecretRef:
    name: str
    allowed_hosts: tuple

    def _validate(self):
        # object.__new__ shell: no stored fields, fail closed as
        # ValueError for masked()/allows(), never AttributeError.
        if not _has_stored_fields(self, {"name", "allowed_hosts"}):
            raise ValueError("secret ref fields missing")
        _plain(self.name, "secret name", 100)
        # A bare string is not a host list: "api.example.com" as
        # allowed_hosts made allows() a substring test, so "example"
        # and "api" were approved hosts. Frozen does not stop
        # object.__setattr__ from restoring that string after
        # construction, so allows()/masked() revalidate at use.
        if type(self.allowed_hosts) not in (tuple, list) \
                or not self.allowed_hosts or len(self.allowed_hosts) > 100:
            raise ValueError("allowed_hosts required")
        hosts = tuple(_plain_host(h) for h in self.allowed_hosts)
        if len({_identity_key(h) for h in hosts}) != len(hosts):
            raise ValueError("allowed_hosts duplicates")
        return hosts

    def __post_init__(self):
        object.__setattr__(self, "allowed_hosts", self._validate())

    def masked(self):
        try:
            self._validate()
        except (ValueError, TypeError, AttributeError):
            # Never echo a mutated name: it may carry invisible glyphs
            # that mint a parallel secret identity in the prompt.
            return "secret://invalid (value hidden)"
        return f"secret://{self.name} (value hidden)"

    def allows(self, host):
        try:
            return _plain_host(host) in self._validate()
        except (ValueError, TypeError, AttributeError):
            return False
    # deliberately no value field: model/tool prompt can never contain it


@dataclass
class ModelPolicy:
    allow: tuple
    budget_usd: float = 1.0
    spent_usd: float = 0.0
    cooldown_until: dict = field(default_factory=dict)

    def __post_init__(self):
        # allow="flash-lite" (a string) made membership a substring test:
        # choose("flash") returned a model nobody allowed.
        if type(self.allow) not in (tuple, list) or len(self.allow) > 100:
            raise ValueError("allow must be a tuple of models")
        self.allow = tuple(_plain(m, "model") for m in self.allow)
        # Case twins are one model identity: allow=("gpt-5","GPT-5")
        # let the case spelling dodge a cooldown on the honest one.
        if len({_identity_key(m) for m in self.allow}) != len(self.allow):
            raise ValueError("allow duplicates")
        self.budget_usd = _finite_number(self.budget_usd, "budget_usd")
        self.spent_usd = _finite_number(self.spent_usd, "spent_usd")
        if self.budget_usd < 0 or self.spent_usd < 0:
            raise ValueError("budget/spent must not be negative")
        if type(self.cooldown_until) is not dict \
                or len(self.cooldown_until) > 1000:
            raise ValueError("cooldown_until must be a dict")
        cooldown = {}
        for m, t in self.cooldown_until.items():
            key = _identity_key(_plain(m, "model"))
            cooldown[key] = max(cooldown.get(key, float("-inf")),
                                _finite_number(t, "cooldown"))
        self.cooldown_until = cooldown

    def choose(self, preferred, now=None):
        try:
            # object.__new__ shell: class-level defaults (budget 1.0)
            # must not attest a policy nobody constructed.
            if not _has_stored_fields(self, {
                    "allow", "budget_usd", "spent_usd",
                    "cooldown_until"}):
                return None
            moment = _now(now)
            spent = _finite_number(self.spent_usd, "spent_usd")
            budget = _finite_number(self.budget_usd, "budget_usd")
            # Revalidate mutated state: allow="flash-lite" (str) turned
            # membership back into a substring grant for "flash", and a
            # string cooldown crashed choose() with TypeError.
            if type(self.allow) is not tuple or len(self.allow) > 100:
                return None
            allow = tuple(_plain(m, "model") for m in self.allow)
            if len({_identity_key(m) for m in allow}) != len(allow):
                return None
            if type(self.cooldown_until) is not dict \
                    or len(self.cooldown_until) > 1000:
                return None
            cooldown = {}
            for m, t in self.cooldown_until.items():
                key = _identity_key(_plain(m, "model"))
                cooldown[key] = max(cooldown.get(key, float("-inf")),
                                    _finite_number(t, "cooldown"))
        except (ValueError, TypeError, AttributeError):
            return None
        if spent >= budget:
            return None  # HALT, no silent switch
        candidates = [preferred, *allow] \
            if type(preferred) is str else list(allow)
        for model in candidates:
            if model in allow \
                    and cooldown.get(_identity_key(model), 0) <= moment:
                return model
        return None

    def charge(self, usd):
        if not _has_stored_fields(self, {"spent_usd"}):
            raise ValueError("policy fields missing")
        amount = _finite_number(usd, "charge")
        if amount < 0:
            raise ValueError("negative charge")
        total = _finite_number(self.spent_usd, "spent_usd") + amount
        if not math.isfinite(total):
            raise ValueError("charge overflow")
        self.spent_usd = total

    def cooldown(self, model, seconds, now=None):
        span = _finite_number(seconds, "cooldown seconds")
        if span < 0 or span > 86400:
            raise ValueError("cooldown seconds out of range")
        # Casefold key: cooldown("GPT-5") must bind choose("gpt-5").
        name = _identity_key(_plain(model, "model"))
        if type(getattr(self, "cooldown_until", None)) is not dict:
            raise ValueError("cooldown_until must be a dict")
        # The 1000 cap was init-only: cooldown() grew the dict without
        # bound, one invented model at a time.
        found, _ = _safe_item(self.cooldown_until, name)
        if not found and len(self.cooldown_until) >= 1000:
            raise ValueError("cooldown_until bounded")
        try:
            self.cooldown_until[name] = _now(now) + span
        except BaseException:  # noqa: BLE001 - hostile planted key
            raise ValueError("cooldown_until unavailable") from None


_FORBIDDEN_PERMISSIONS = {"exec_full", "full_exec", "*", "all"}


def _plain_permission(v):
    perm = _plain(v, "permission", 100).lower()
    # EXEC_FULL / exec-full / "exec full" are the same grant spelled
    # around the check; normalise separators before comparing.
    normalised = perm.replace("-", "_").replace(" ", "_")
    # Separator spellings are the same grant: exec__full / exec.full /
    # exec/full / execfull / all.* compact to the forbidden words.
    compact = "".join(c for c in perm if c.isalnum())
    # Same-script twins are the same grant too: exec_fu11 / exec_fuII /
    # a11 / aII read as exec_full / all, and the identity skeleton
    # already folds 1/l/i and 0/o for model/host identity -- the
    # permission check was the mirror still comparing raw spelling
    # (probed 2026-12-17). Scoped names (list_all_files, a11_files)
    # compact to longer words and stay legal.
    if normalised in _FORBIDDEN_PERMISSIONS \
            or _identity_key(compact) in {"execfu11", "fu11exec", "a11"}:
        raise ValueError("exec_full forbidden")
    return perm


def _is_tool_journal_entry(event) -> bool:
    """True when an event reads as a gateway tool attestation.

    The reserved prefix is "tool:"; same-script and separator twins
    (t00l:, too1:, t001:, "tool :", t-o-o-l:) read as the same
    attestation and must not be mintable by operator notes or pass
    the gateway scan unseen (probed 2026-12-17). Only the head
    before the first colon is judged, compacted to alphanumerics
    and skeleton-folded, so "toolbox: opened" and "note: t00l"
    stay legal notes.
    """
    if type(event) is not str or ":" not in event:
        return False
    head = "".join(c for c in event.split(":", 1)[0] if c.isalnum())
    return bool(head) and _identity_key(head) == "t001"


@dataclass(frozen=True)
class SkillManifest:
    name: str
    version: str
    provenance: str
    tests: tuple
    permissions: tuple = ()

    def validate(self):
        """Re-attest the manifest at use, not only at construction.

        Frozen does not stop object.__setattr__: a reviewed manifest
        with permissions=("read",) could be mutated to ("exec_full",)
        and still read as the attested skill. Consumers call this
        before trusting name/provenance/permissions; it returns self
        so ``manifest.validate().permissions`` is the checked form.
        """
        # object.__new__ shell: missing stored fields are a
        # ValueError like every other invalid manifest, never
        # AttributeError escaping the fail-closed path.
        if not _has_stored_fields(self, {
                "name", "version", "provenance", "tests",
                "permissions"}):
            raise ValueError("skill manifest fields missing")
        _plain(self.name, "skill", 100)
        _plain(self.version, "version", 50)
        _plain(self.provenance, "provenance", 300)
        if type(self.tests) not in (tuple, list) \
                or not self.tests or len(self.tests) > 100:
            raise ValueError("skill needs tests")
        tests = tuple(_plain(t, "test", 200) for t in self.tests)
        if len(set(tests)) != len(tests):
            raise ValueError("skill tests duplicates")
        if type(self.permissions) not in (tuple, list) \
                or len(self.permissions) > 100:
            raise ValueError("permissions must be a tuple")
        permissions = tuple(_plain_permission(p)
                            for p in self.permissions)
        if len(set(permissions)) != len(permissions):
            raise ValueError("skill permissions duplicates")
        object.__setattr__(self, "tests", tests)
        object.__setattr__(self, "permissions", permissions)
        return self

    def __post_init__(self):
        self.validate()

    @classmethod
    def parse(cls, text):
        if type(text) is not str or len(text) > 20000:
            raise ValueError("manifest size")
        fields = {}
        for line in text.splitlines():
            if not line.strip():
                continue
            # Indented / dash / colon-less lines and unknown keys were
            # silently dropped: a reviewed "admin: true" or an indented
            # second provenance vanished from the attested manifest.
            if line.startswith((" ", "\t", "-")) or ":" not in line:
                raise ValueError("skill manifest line invalid")
            key, value = line.split(":", 1)
            key = key.strip().lower()
            if key not in {"name", "version", "provenance", "tests",
                           "permissions"}:
                # Never echo the unknown key: it is attacker text up
                # to the 20k manifest cap, leaked into errors/logs.
                raise ValueError("skill unknown key")
            # Duplicate keys were last-wins: a second name/provenance
            # line silently replaced the reviewed one.
            if key in fields:
                raise ValueError(f"skill duplicate {key}")
            fields[key] = value.strip()
        for req in ("name", "version", "provenance", "tests"):
            if not fields.get(req):
                raise ValueError(f"skill missing {req}")
        tests = tuple(t.strip() for t in fields["tests"].split(",")
                      if t.strip())
        perms = tuple(p.strip()
                      for p in fields.get("permissions", "").split(",")
                      if p.strip())
        return cls(fields["name"], fields["version"],
                   fields["provenance"], tests, perms)


# Fail closed on tool names: only known read-only tools run without an
# exact approval. "EXEC", " exec", "shell", "write" and every unknown
# tool used to fall through to OK because only four exact spellings
# were gated.
_SAFE_TOOLS = frozenset({"read", "search", "recall", "list", "get", "check"})
_APPROVAL_TOOLS = frozenset({
    "exec", "shell", "send_external", "publish", "delete", "delete_all",
    "write", "network",
})


@dataclass(frozen=True)
class SandboxPolicy:
    enabled: bool = True
    network: bool = False
    read_only_corpus: bool = True
    cpu_seconds: int = 30
    memory_mb: int = 512

    def _validate(self):
        if not _has_stored_fields(self, {
                "enabled", "network", "read_only_corpus",
                "cpu_seconds", "memory_mb"}):
            raise ValueError("sandbox fields missing")
        if self.enabled is not True:
            raise ValueError("sandbox cannot be disabled in Highlander")
        if type(self.network) is not bool \
                or type(self.read_only_corpus) is not bool:
            raise ValueError("sandbox flags must be bool")
        if type(self.cpu_seconds) is not int \
                or not 1 <= self.cpu_seconds <= 3600:
            raise ValueError("cpu_seconds out of range")
        if type(self.memory_mb) is not int \
                or not 16 <= self.memory_mb <= 65536:
            raise ValueError("memory_mb out of range")

    def __post_init__(self):
        self._validate()

    def check_tool(self, tool, approval: ApprovalReceipt | None,
                   args, session_id, now=None):
        try:
            # Revalidate at use: object.__setattr__ could flip enabled
            # to False or network to a truthy string after construction
            # and check_tool still attested {"status": "OK", ...}.
            self._validate()
        except (ValueError, TypeError, AttributeError):
            return {"status": "HALT", "reason": "invalid sandbox state"}
        try:
            _plain(tool, "tool", 100)
            _plain(session_id, "session")
            _canonical_args(args)
        except (ValueError, TypeError, AttributeError):
            return {"status": "HALT", "reason": "invalid tool call"}
        if tool in _SAFE_TOOLS:
            return {"status": "OK", "sandbox": True,
                    "network": self.network}
        if tool in _APPROVAL_TOOLS:
            if type(approval) is not ApprovalReceipt \
                    or not approval.valid_for(tool, args, session_id, now):
                return {"status": "HALT",
                        "reason": "exact approval required"}
            return {"status": "OK", "sandbox": True,
                    "network": self.network}
        return {"status": "HALT", "reason": "unknown tool"}


@dataclass
class Session:
    session_id: str
    parent_id: str | None = None
    branch: str = "main"
    journal: list = field(default_factory=list)

    def __post_init__(self):
        _plain(self.session_id, "session")
        if self.parent_id is not None:
            _plain(self.parent_id, "parent session")
        _plain(self.branch, "branch", 100)
        if type(self.journal) is not list or len(self.journal) > 1000:
            raise ValueError("journal bounded")
        for event in self.journal:
            if _is_tool_journal_entry(_plain(event, "event", 500)):
                raise ValueError("journal tool entries are gateway-only")

    def log(self, event):
        if type(getattr(self, "journal", None)) is not list \
                or len(self.journal) >= 1000:
            raise ValueError("journal bounded")
        # _plain refuses interior newlines/controls: an event must not
        # forge extra journal lines. The tool: prefix is reserved for
        # gateway attestations, so log("tool:exec:OK") cannot forge one.
        plain = _plain(event, "event", 500)
        if _is_tool_journal_entry(plain):
            raise ValueError("journal tool entries are gateway-only")
        self.journal.append(plain)

    def _log_gateway(self, event):
        if type(getattr(self, "journal", None)) is not list \
                or len(self.journal) >= 1000:
            raise ValueError("journal bounded")
        self.journal.append(_plain(event, "event", 500))


class Gateway:
    """One contract for session/channel/tool/approval/automation journal."""

    _MAX_SESSIONS = 10000

    def __init__(self, policy: ModelPolicy):
        if type(policy) is not ModelPolicy:
            raise TypeError("policy must be ModelPolicy")
        self.policy = policy
        self.sandbox = SandboxPolicy()
        self.sessions = {}
        # Gateway-owned record of the tool attestations it issued per
        # session: session.journal is a view, so a direct append of
        # "tool:exec:OK" (or a foreign Session inserted into the dict)
        # cannot forge an attestation the gateway never made.
        self._tool_journal = {}

    def open_session(self, branch="main", parent_id=None):
        if type(getattr(self, "sessions", None)) is not dict \
                or len(self.sessions) >= self._MAX_SESSIONS:
            raise ValueError("sessions bounded")
        # Lineage must be real: open_session(parent_id="nonexistent")
        # attested a branch of a session that never existed, and key
        # presence alone attested a forged parent -- an
        # object.__new__(Session) shell or a plain object() inserted
        # into the dict, a real Session aliased under a foreign key,
        # or a parent with no gateway tool journal. The parent must
        # be the exact Session its key names, with its journal, as
        # run_tool requires.
        if parent_id is not None:
            # _safe_item: a planted hostile key hash-colliding with
            # parent_id leaked BaseException(secret) via .get()
            # (probe 2026-12-17); exact-str session_id compare too.
            found, parent = _safe_item(self.sessions, parent_id) \
                if type(parent_id) is str else (False, None)
            journal = getattr(self, "_tool_journal", None)
            journal_found, parent_journal = _safe_item(
                journal, parent_id) if type(journal) is dict \
                and type(parent_id) is str else (False, None)
            if not found or type(parent) is not Session \
                    or not _exact_str_eq(
                        getattr(parent, "session_id", None), parent_id) \
                    or not journal_found \
                    or type(parent_journal) is not list:
                raise ValueError("unknown parent session")
        session = Session(uuid.uuid4().hex, parent_id,
                          _plain(branch, "branch", 100))
        try:
            self.sessions[session.session_id] = session
            if type(getattr(self, "_tool_journal", None)) is dict:
                self._tool_journal[session.session_id] = []
        except BaseException:  # noqa: BLE001 - hostile planted key
            raise ValueError("sessions unavailable") from None
        return session

    def branch(self, session_id, name):
        sessions = getattr(self, "sessions", None)
        found, _ = _safe_item(sessions, session_id) \
            if type(session_id) is str \
            and type(sessions) is dict else (False, None)
        if not found:
            raise ValueError("unknown session")
        return self.open_session(name, parent_id=session_id)

    def run_tool(self, session_id, tool, args, approval=None, now=None):
        sessions = getattr(self, "sessions", None)
        found, session = _safe_item(sessions, session_id) \
            if type(session_id) is str \
            and type(sessions) is dict else (False, None)
        if not found:
            return {"status": "HALT", "reason": "unknown session"}
        # Mutated sandbox/session state must fail closed, not crash or
        # attest OK through a substituted checker. Journal capacity is
        # checked before consume: a full journal used to burn the
        # one-time approval and then raise instead of returning HALT.
        # getattr, not attribute access: an object.__new__(Session)
        # shell in the dict (or an empty Gateway) must HALT, not
        # crash the fail-closed path with AttributeError.
        tool_journal = getattr(self, "_tool_journal", None)
        issued_found, issued = _safe_item(tool_journal, session_id) \
            if type(tool_journal) is dict else (False, None)
        if type(getattr(self, "sandbox", None)) is not SandboxPolicy \
                or type(session) is not Session \
                or not _exact_str_eq(
                    getattr(session, "session_id", None), session_id) \
                or type(getattr(session, "journal", None)) is not list \
                or not issued_found or type(issued) is not list:
            return {"status": "HALT", "reason": "invalid gateway state"}
        # The journal's tool entries must be exactly the ones this
        # gateway issued, in order; operator notes via log() stay
        # legal, forged tool attestations halt the session.
        # Length cap BEFORE the scan: a mutated 2M-entry journal was
        # rescanned whole (~3.6s) before the bounded check below
        # could HALT -- a DoS sink in the fail-closed path itself.
        if len(session.journal) > 1000 or len(issued) > 1000:
            return {"status": "HALT", "reason": "journal bounded"}
        seen_tool_entries = []
        for event in session.journal:
            if type(event) is not str:
                return {"status": "HALT",
                        "reason": "invalid gateway state"}
            if _is_tool_journal_entry(event):
                seen_tool_entries.append(event)
            else:
                try:
                    _plain(event, "event", 500)
                except ValueError:
                    return {"status": "HALT",
                            "reason": "invalid gateway state"}
        # Exact-str issued entries only: list == consulted a planted
        # element's __eq__, which attested a forged journal entry
        # (always-True) or leaked BaseException(secret) (probe
        # 2026-12-17). After this gate the compare is str/str only.
        if any(type(entry) is not str
               or not _is_tool_journal_entry(entry) for entry in issued):
            return {"status": "HALT", "reason": "invalid gateway state"}
        if seen_tool_entries != issued:
            return {"status": "HALT", "reason": "invalid gateway state"}
        if len(session.journal) >= 1000:
            return {"status": "HALT", "reason": "journal bounded"}
        result = self.sandbox.check_tool(tool, approval, args,
                                         session_id, now)
        if result["status"] == "OK" and tool in _APPROVAL_TOOLS:
            # Consume is the attestation: if it does not land (receipt
            # spent/revoked between check and consume), do not run.
            if not approval.consume(tool, args, session_id, now):
                result = {"status": "HALT",
                          "reason": "approval not consumed"}
        label = tool if type(tool) is str and tool in (
            _SAFE_TOOLS | _APPROVAL_TOOLS) else "invalid"
        entry = f"tool:{label}:{result['status']}"
        session._log_gateway(entry)
        issued.append(entry)
        return result
