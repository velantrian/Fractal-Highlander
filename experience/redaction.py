from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

REDACTED = "[REDACTED]"
# Marker for a container that loops back to an ancestor: the value is dropped
# instead of recursing until RecursionError (CX, 2026-12-15).
CYCLE = "[CYCLE]"
# Marker past the nesting bound: fail closed, never crash, never leak.
TOO_DEEP = "[TOO_DEEP]"
_MAX_DEPTH = 32
_MAX_ITEMS = 10_000
TRUNCATED = "[TRUNCATED]"

SENSITIVE_KEYS = {
    "authorization",
    "openai_api_key",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "password",
    "passwd",
    "pwd",
    "pass",
    "secret",
    "secret_key",
    "token",
    "client_secret",
    "auth_token",
    "x_api_key",
    "private_key",
    "session_token",
    "csrf_token",
    "cookie",
    "set_cookie",
    "credential",
    "credentials",
    "jwt",
    "bearer",
    "aws_secret_access_key",
    "aws_session_token",
}
# Any key ending in one of these names a credential however it is prefixed
# (client_secret, auth_token, x_api_key, db_pass, ...). Plain words that
# merely contain the letters (secretary, token_count, compass) do not match.
_SENSITIVE_SUFFIXES = (
    "_api_key",
    "_apikey",
    "_secret",
    "_secret_key",
    "_access_key",
    "_private_key",
    "_encryption_key",
    "_signing_key",
    "_master_key",
    "_session_key",
    "_auth_key",
    "_token",
    "_password",
    "_passwd",
    "_pwd",
    "_pass",
    "_credential",
    "_credentials",
    "_authorization",
)
# Credential word in the middle (my_password_hash, aws_secret_access_key,
# user_token_value). Benign counters/identifiers stay readable.
_SENSITIVE_INFIXES = ("_password_", "_passwd_", "_secret_", "_credential_", "_credentials_")
_BENIGN_KEYS = {"token_count", "token_limit", "token_id", "password_policy", "secretary"}

# Authorization: <scheme> <value>. Known single-value schemes keep their
# label/quotes; Digest params (response=<hash>, ...) are credential
# material to the end of the line; any other scheme's value is redacted.
AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization\s*:\s*)"
    r"(?:(?P<scheme>bearer|basic|token|apikey|api-key)\s+"
    r"(?P<q>[\"']?)(?P<val>[^\s\"']+)(?P=q)"
    r"|digest\s+[^\r\n]+"
    r"|[A-Za-z][A-Za-z0-9_-]*\s+[^\s]+"
    r"|[^\s]+)"
)
# Bare "Bearer <token-like>" in logs. The token must look like a credential
# (8+ token characters) so prose like "bearer of news" survives.
BARE_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._~+/=-]{8,})")
# Candidate KEY=value / KEY: value / "KEY": "value" assignments. The key is
# judged by _is_sensitive_key (same policy as dict keys), so prefixed and
# suffixed credential names (aws_secret_access_key, my_password_hash,
# api.key, db_pass) redact while safe=value / token_count=450 survive.
# Quoted values may contain escaped quotes and spaces.
ASSIGNMENT_RE = re.compile(
    r"(?P<quote>[\"']?)(?P<key>[A-Za-z\uff21-\uff3a\uff41-\uff5a\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u043a\u043c\u043d\u0442\u0432\u0410\u0415\u041e\u0420\u0421\u0423\u0425\u041a\u041c\u041d\u0422\u0412]"
    r"(?:[A-Za-z0-9_.\-\uff21-\uff3a\uff41-\uff5a\uff10-\uff19\uff3f\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff"
    r"\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u043a\u043c\u043d\u0442\u0432\u0410\u0415\u041e\u0420\u0421\u0423\u0425\u041a\u041c\u041d\u0422\u0412]){0,127})(?P=quote)"
    r"(?P<sep>\s*[:=]\s*)"
    r"(?:(?P<vq>[\"'])(?P<qval>(?:\\.|(?!\4).)*?)(?P=vq)"
    r"|(?P<val>[^\s\"',;\]}]+))"
)
# PEM private-key blocks and bare JWTs are credentials wherever they appear.
PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")


def _normalize_key(key: str) -> str:
    """Fold camelCase, separators and invisible format chars to snake_case.

    myToken / api.key / api-key / token<ZWSP> must meet the same policy as
    my_token / api_key; a look-alike spelling is not a different key.
    """
    # NFKC first: fullwidth "ａｐｉ＿ｋｅｙ" is the api_key key, not a
    # different spelling that walks past the policy.
    key = unicodedata.normalize("NFKC", key)
    # Cyrillic look-alikes fold to Latin: "toke\u0430" is the token key.
    homoglyphs = str.maketrans(
        "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u043a\u043c\u043d\u0442\u0432"
        "\u0410\u0415\u041e\u0420\u0421\u0423\u0425\u041a\u041c\u041d\u0422\u0412",
        "aeopcyxkmntbAEOPCYXKMHTB",
    )
    cleaned = "".join(
        ch for ch in key.translate(homoglyphs) if ch.isprintable() and not ch.isspace()
    )
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cleaned)
    snake = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", snake)
    return re.sub(r"[^A-Za-z0-9]+", "_", snake).strip("_").lower()


def _is_sensitive_key(normalized_key: str) -> bool:
    key = _normalize_key(normalized_key)
    if key in _BENIGN_KEYS:
        return False
    if key in SENSITIVE_KEYS or key.endswith(_SENSITIVE_SUFFIXES):
        return True
    if any(infix in key for infix in _SENSITIVE_INFIXES):
        return True
    # user_token_value / token_value, but not token_count (benign above).
    return "_token_" in key


def redact_text(text: str | None) -> str | None:
    """Redact bounded secret-like forms before Experience persistence or hashing."""
    if text is None:
        return None
    if not isinstance(text, str):
        raise TypeError(f"redact_text expects str or None, got {type(text).__name__}")
    redacted = PEM_RE.sub(REDACTED, text)
    def _auth(match: re.Match) -> str:
        if match.group("scheme"):
            return (
                f"{match.group(1)}{match.group('scheme')} "
                f"{match.group('q')}{REDACTED}{match.group('q')}"
            )
        return f"{match.group(1)}{REDACTED}"

    redacted = AUTH_HEADER_RE.sub(_auth, redacted)
    redacted = BARE_BEARER_RE.sub(lambda match: f"{match.group(1)}{REDACTED}", redacted)
    redacted = JWT_RE.sub(REDACTED, redacted)

    def _assignment(match: re.Match) -> str:
        # Authorization was handled above with its scheme preserved;
        # re-matching it here would eat the scheme word as the value.
        if _normalize_key(match.group("key")) == "authorization":
            return match.group(0)
        if (match.group("val") or match.group("qval")) == REDACTED:
            return match.group(0)
        if not _is_sensitive_key(match.group("key")):
            # A benign outer assignment must not swallow a nested secret:
            # https://host/?api_key=... matches as key=https first, so
            # rescan the (strictly smaller) value before returning it.
            quote = match.group("vq") or ""
            inner = match.group("qval") if quote else match.group("val")
            return (
                f"{match.group('quote')}{match.group('key')}{match.group('quote')}"
                f"{match.group('sep')}{quote}{redact_text(inner)}{quote}"
            )
        quote = match.group("vq") or ""
        return (
            f"{match.group('quote')}{match.group('key')}{match.group('quote')}"
            f"{match.group('sep')}{quote}{REDACTED}{quote}"
        )

    return ASSIGNMENT_RE.sub(_assignment, redacted)


def redact_value(value: Any, *, key: str | None = None) -> Any:
    """Apply the single bounded Experience redaction policy recursively.

    Containers are bounded: cycles become ``[CYCLE]``, nesting past
    ``_MAX_DEPTH`` becomes ``[TOO_DEEP]``, and non-finite floats become
    ``None`` so no persisted JSON can carry NaN/Infinity. Sets and bytes
    keep their type (redacted inside) so JSON encoding downstream still
    fails closed on them instead of silently coercing.
    """
    return _redact_value(value, key=key, depth=0, path=frozenset())


def _redact_value(value: Any, *, key: str | None, depth: int, path: frozenset) -> Any:
    if key is not None and _is_sensitive_key(key):
        return REDACTED
    if isinstance(value, dict):
        if id(value) in path:
            return CYCLE
        if depth >= _MAX_DEPTH:
            return TOO_DEEP
        inner = path | {id(value)}
        out: dict[str, Any] = {}
        for index, (item_key, item_value) in enumerate(value.items()):
            if index >= _MAX_ITEMS:
                out[TRUNCATED] = TRUNCATED
                break
            # The key itself may carry a secret ("TOKEN=..." as a key);
            # str() collisions ({1: .., "1": ..}) keep the first entry
            # instead of silently overwriting it.
            clean_key = redact_text(str(item_key)) or ""
            if clean_key in out:
                continue
            out[clean_key] = _redact_value(
                item_value, key=str(item_key), depth=depth + 1, path=inner
            )
        return out
    if isinstance(value, (list, tuple)):
        if id(value) in path:
            return CYCLE
        if depth >= _MAX_DEPTH:
            return TOO_DEEP
        inner = path | {id(value)}
        out_list = [
            _redact_value(item, key=None, depth=depth + 1, path=inner)
            for item in value[:_MAX_ITEMS]
        ]
        if len(value) > _MAX_ITEMS:
            out_list.append(TRUNCATED)
        return out_list
    if isinstance(value, (set, frozenset)):
        if id(value) in path:
            return CYCLE
        if depth >= _MAX_DEPTH:
            return TOO_DEEP
        inner = path | {id(value)}
        items = [
            _redact_value(item, key=None, depth=depth + 1, path=inner)
            for item in list(value)[:_MAX_ITEMS]
        ]
        if len(value) > _MAX_ITEMS:
            items.append(TRUNCATED)
        return type(value)(items)
    if isinstance(value, (bytes, bytearray)):
        redacted = redact_text(bytes(value).decode("utf-8", errors="replace"))
        return redacted.encode("utf-8")
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
