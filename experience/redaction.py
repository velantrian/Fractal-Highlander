from __future__ import annotations

import math
import re
from functools import lru_cache
import unicodedata
from bisect import bisect_left
from typing import Any

# Mirror of core.text_utils.safe_type_name: standalone module (import
# must not pull core), pinned by
# tests/test_outer_type_name_log_forging_hardening.py.
_SAFE_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}")


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verbatim with its secret at every unwrapped site in this
    # module (safe_type_name, redact_text, _key_text, _redact_value;
    # 2026-12-17 probe 29/32 leaked). Sync pure classification, no
    # await point: a forged BaseException is just "not that type",
    # an honest refusal. Same mirror as core/read_receipts.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def safe_type_name(value) -> str:
    try:
        name = value.__name__ if _isinstance_safe(value, type) else type(value).__name__
    except BaseException:
        return "object"
    if type(name) is not str or not _SAFE_TYPE_NAME.fullmatch(name):
        return "object"
    return name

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
    "session",
    "sid",
    "auth",
    "passphrase",
    "otp",
    "totp",
    "seed_phrase",
    "mnemonic",
    "client_assertion",
    "passcode",
    "security_code",
    "cvv",
    "cvc",
    "card_number",
    "credit_card_number",
    "connection_string",
    "dsn",
    # Session/subscription identifiers are bearer-equivalent in logs:
    # X-Session-Id / Ocp-Apim-Subscription-Key headers leaked verbatim.
    "session_id",
    "x_session_id",
    "subscription_key",
    "pwd_hash",
    # Signed-URL signature params (Azure SAS sig=, X-Amz-Signature=):
    # the signature alone authorises the request.
    "sig",
    "signature",
    "\u043f\u0430\u0440\u043e\u043b\u044c",  # пароль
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
    "_session",
    "_sid",
    "_auth",
    "_passphrase",
    "_access_key_id",
    "_otp",
    "_totp",
    "_seed_phrase",
    "_mnemonic",
    "_client_assertion",
    "_passcode",
    "_security_code",
    "_cvv",
    "_cvc",
    "_card_number",
    "_connection_string",
    "_session_id",
    "_subscription_key",
    "_signature",
)
# Credential word in the middle (my_password_hash, aws_secret_access_key,
# user_token_value). Benign counters/identifiers stay readable.
_SENSITIVE_INFIXES = ("_password_", "_passwd_", "_pwd_", "_secret_", "_credential_", "_credentials_")
_BENIGN_KEYS = {"token_count", "token_limit", "token_id", "token_type",
                "password_policy", "password_length", "secretary",
                "otp_length", "totp_period", "mnemonic_length",
                "passcode_length", "card_number_last4"}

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
BARE_BEARER_RE = re.compile(
    r"(?i)\b(bearer\s+)(?P<q>[\"']?)([A-Za-z0-9._~+/=-]{8,})(?P=q)")
# Bare "Basic <base64>" (no Authorization: label): the value must look
# like base64 credentials (digit / + / / padding), so prose such as
# "basic understanding" survives. Quoted form likewise.
BARE_BASIC_RE = re.compile(
    r"(?i)\b(basic\s+)(?P<q>[\"']?)([A-Za-z0-9+/]{8,}={0,2})(?P=q)"
    r"(?![A-Za-z0-9+/=])")
# Candidate KEY=value / KEY: value / "KEY": "value" assignments. The key is
# judged by _is_sensitive_key (same policy as dict keys), so prefixed and
# suffixed credential names (aws_secret_access_key, my_password_hash,
# api.key, db_pass) redact while safe=value / token_count=450 survive.
# Quoted values may contain escaped quotes and spaces.
ASSIGNMENT_RE = re.compile(
    r"(?P<quote>[\"']?)(?P<key>(?:[A-Za-z\uff21-\uff3a\uff41-\uff5a\u00c0-\u024f\u0370-\u03ff\u0400-\u052f\u0530-\u058f\u2460-\u24ff\U0001d400-\U0001d7ff]"
    r"|\\u[0-9a-fA-F]{4}|%[0-9a-fA-F]{2})"
    r"(?:[A-Za-z0-9_.\-\uff21-\uff3a\uff41-\uff5a\uff10-\uff19\uff3f\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff"
    r"\u00a0\u2000-\u200a\u202f\u205f\u3000\u2800\u303f\u3164\u115f\u1160\u17b4\u17b5\uffa0\ufffc"
    r"\ue000-\uf8ff\ufe00-\ufe0f\U000e0000-\U000e007f"
    r"\u00c0-\u024f\u0300-\u036f\u0370-\u03ff\u0400-\u052f\u0530-\u058f\u2460-\u24ff\U0001d400-\U0001d7ff]"
    r"|\\u[0-9a-fA-F]{4}|%[0-9a-fA-F]{2}){0,127})(?P=quote)"
    # Separator twins are the same assignment: escaped (\u003d, &#61;,
    # &equals;), fullwidth/small/script colon and equals shapes
    # (colon set mirrors core.text_utils IDENTIFIER_COLON_LOOKALIKES
    # plus the NFKC forms a recogniser must accept, not refuse), and
    # the hash-rocket / arrow spellings -- "password => <v>" used to
    # redact only ">" and leave the value open (probed 2026-12-16:
    # 16 separator spellings leaked verbatim).
    r"(?P<sep>\s*(?:=>|->|[:=]|%3[dD]|%3[aA]|\\u003[dD]|\\u003[aA]"
    r"|&#(?:61|58);|&#[xX]3[dDaA];|&(?:equals|colon);"
    r"|[\uff1a\ufe55\ufe13\u2236\ua789\u02f8\u0589\u02d0\u02d1\u205a\u205d"
    r"\u0703-\u0709\u1365\u1366\u1804\u2982\u2af6\ua6f4\u16ec"
    r"\U00010781\U00010782\U00012471\U00012472\U0001da8a"
    r"\uff1d\ufe66\u207c\u208c])\s*)"
    # Quoted value: escape pairs or any char except backslash/closing
    # quote, possessive -- the old (?:\\.|(?!\4).)*? overlapped on
    # backslashes and backtracked exponentially on an unclosed value
    # with escaped quotes (probed 2026-12-16: 78 chars hung >9s).
    # Spelled as lookahead + backreference: same no-backtrack match as
    # "*+", which Python 3.10's re refuses to compile.
    r"(?:(?P<vq>[\"'])(?=(?P<qval>(?:\\.|(?![\\])(?!\4).)*))(?P=qval)(?P=vq)"
    r"|(?P<vq2>[\"'])(?P<qval2>[^\r\n]*)"
    r"|(?P<val>[^\s\"',;\]}]+))"
)
# PEM private-key blocks and bare JWTs are credentials wherever they appear.
PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|.*)",
    re.DOTALL,
)
# Whole Cookie/Set-Cookie value: later pairs (session=...) are credentials
# even though only the first pair follows the colon.
COOKIE_RE = re.compile(r"(?i)\b((?:set-)?cookie\s*:\s*)[^\r\n]*")
# URL userinfo: scheme://user:password@host always; scheme://<token>@host
# when the userinfo is long/mixed enough to be a credential, not "git".
URL_USERINFO_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9+.-]{0,31}://)([^/@\s:]+)(?::([^/@\s]*))?@"
)
# password/passphrase after a colon may be a multi-word phrase: the rest
# of the line is credential material (fail closed over prose).
PASSPHRASE_RE = re.compile(
    r"(?i)(\b(?:password|passwd|passphrase|passcode|\u043f\u0430\u0440\u043e\u043b\u044c)\s*:\s*)[^\r\n]+"
    r"|(\b(?:seed[_\- ]phrase|mnemonic)\s*[:=]\s*)[^\r\n]+"
    # A connection string / DSN carries its password inside a
    # semicolon list an assignment value would stop at: to EOL.
    r"|(\b(?:connection[_\- ]string|dsn)\s*[:=]\s*)[^\r\n]+"
)

# Header/phrase keys judged on the homoglyph-folded copy (1:1 char map,
# so spans apply to the original): "pa\u0455sword: alpha beta" and
# "c\u043e\u043ekie: a=b; theme=dark" are the password/cookie headers,
# and their material runs to the end of the line. The ASCII regexes
# above cannot see the twin spelling; assignment alone would redact
# only the first word/pair and leave the rest open.
# Colon-like separators for the header/phrase pass: ASCII plus the
# fullwidth/small/vertical and modifier/ratio/two-dot twins, and the
# escaped spellings. "password<fullwidth colon> alpha beta" is the
# passphrase header; assignment alone would leave "beta" open.
_COLON_SEPS = (":", "\uff1a", "\ufe55", "\ufe13", "\u02d0", "\u205a",
               "\u2236", "\\u003a", "\\u003A", "&#58;", "&#x3a;", "&#x3A;",
               "&colon;", "%3a", "%3A",
               # Arrow/hash-rocket phrase spelling runs to EOL like the
               # colon form ("password -> alpha beta"); it also covers
               # the nested "note=password -> <v>" the assignment value
               # boundary would otherwise split.
               "->", "=>")
_HEADER_TWIN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])(?:[A-Za-z0-9]+[_-]){0,4}?"
    r"(?P<key>authorization|set-cookie|cookie|password|passwd|passphrase|passcode"
    r"|seed[_\- ]phrase|mnemonic)"
    r"(?P<sep>\s*(?P<sepc>->|=>|[:=\uff1a\ufe55\ufe13\u02d0\u205a\u2236\uff1d\ufe66]"
    r"|\\u003[dDaA]|&#(?:61|58);|&#[xX]3[dDaA];|&(?:equals|colon);"
    r"|%3[dDaA])\s*)(?P<rest>[^\r\n]*)"
)
# Fast gate for the separator twins above (same glyph set as the
# ASSIGNMENT_RE sep class), so text whose only separator is a twin
# still reaches the assignment pass instead of returning early.
_SEPARATOR_TWIN_RE = re.compile(
    "[\uff1a\ufe55\ufe13\u2236\ua789\u02f8\u0589\u02d0\u02d1\u205a\u205d"
    "\u0703-\u0709\u1365\u1366\u1804\u2982\u2af6\ua6f4\u16ec"
    "\U00010781\U00010782\U00012471\U00012472\U0001da8a"
    "\uff1d\ufe66\u207c\u208c]"
)
_KNOWN_AUTH_SCHEME_RE = re.compile(
    r"(?i)^(bearer|basic|token|apikey|api-key)(\s+)(\S+)"
)
# Provider credential shapes wherever they appear bare in logs.
PROVIDER_RE = re.compile(
    r"\b(?:sk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[A-Za-z0-9_-]{20,}"
    r"|glpat-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}"
    r"|npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,}"
    # Stripe secret/restricted/webhook keys (pk_ publishable stays),
    # SendGrid, xAI, and a Telegram bot token (<id>:AA<secret>).
    r"|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|whsec_[A-Za-z0-9]{16,}"
    r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"
    r"|xai-[A-Za-z0-9]{20,}"
    # Groq / Replicate / Perplexity keys and an age secret key
    # (bech32, uppercase; the age1... public recipient stays readable).
    r"|gsk_[A-Za-z0-9]{20,}|r8_[A-Za-z0-9]{20,}|pplx-[A-Za-z0-9]{20,}"
    r"|AGE-SECRET-KEY-1[0-9A-Z]{50,}"
    # DigitalOcean, Linear, Supabase service key (sb_publishable_ is
    # public and stays), Doppler, Vault, Slack app-level xapp-
    # (xox* above): all leaked bare (probed 2026-12-16).
    r"|dop_v1_[0-9a-f]{64}|lin_api_[A-Za-z0-9]{32,}|sbp_[0-9a-f]{40}"
    r"|dp\.[a-z]{2,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]{20,}"
    r"|hv[sb]\.[A-Za-z0-9_-]{20,}"
    r"|xapp-\d-[A-Z0-9]+-\d+-[0-9a-f]{32,}"
    r"|\d{6,12}:AA[A-Za-z0-9_-]{30,})\b"
)
# Bare password hashes are credential material wherever they appear
# (shadow-file lines, dumped user tables): bcrypt, unix crypt
# ($1$/$5$/$6$, yescrypt $y$) and argon2 PHC strings. The full
# structure is required, so a "$6" price or "$2b" label stays readable.
PASSWORD_HASH_RE = re.compile(
    r"\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}"
    r"|\$[156]\$(?:rounds=\d+\$)?[./A-Za-z0-9]{1,16}\$[./A-Za-z0-9]{13,}"
    r"|\$y\$[./A-Za-z0-9]+\$[./A-Za-z0-9]+\$[./A-Za-z0-9]+"
    r"|\$argon2(?:id|i|d)\$v=\d+\$m=\d+,t=\d+,p=\d+"
    r"\$[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+"
)
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")


_HOMOGLYPHS = str.maketrans(
    # Cyrillic look-alikes fold to Latin: "toke\u0430", "ap\u0456_key",
    # "pa\u0455sword" are the token/api_key/password keys. The second
    # Cyrillic row covers letters outside the basic block (і ѕ ј ӏ and
    # Cyrillic Supplement ԁ ԛ ԝ) that the first row cannot spell.
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u043a\u043c\u043d\u0442\u0432"
    "\u0410\u0415\u041e\u0420\u0421\u0423\u0425\u041a\u041c\u041d\u0422\u0412"
    "\u0456\u0406\u0455\u0405\u0458\u0408\u04cf\u04c0\u0501\u051b\u051a\u051d\u051c"
    # Greek look-alikes: t\u03bfken is the token key.
    "\u03b1\u03b2\u03b5\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c1\u03c4\u03c5\u03c7\u03c9\u03b6"
    "\u0391\u0392\u0395\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7\u03a9\u0396"
    # Armenian look-alikes: pa\u057d\u057dword / passw\u0585rd leaked
    # (probed 2026-12-16); UTS #39 Latin twins only.
    "\u057d\u0585\u0578\u0555",
    "aeopcyxkmntbAEOPCYXKMHTB"
    "iIsSjJlIdqQwW"
    "abeni" "kuvo" "ptyx" "wz"
    "ABENI" "KUVO" "PTYX" "WZ"
    "sonO",
)


def _normalize_key(key: str, *, force_homoglyphs: bool = False) -> str:
    """Fold camelCase, separators and invisible format chars to snake_case.

    myToken / api.key / api-key / token<ZWSP> must meet the same policy as
    my_token / api_key; a look-alike spelling is not a different key.
    """
    # NFKC first: fullwidth "ａｐｉ＿ｋｅｙ" is the api_key key, not a
    # different spelling that walks past the policy.
    key = re.sub(
        r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), key
    )
    # Percent-encoded spelling is the same key: pass%77ord / %70assword
    # (and one double-encoded layer) must meet the password policy.
    for _ in range(2):
        decoded = re.sub(
            r"%([0-9a-fA-F]{2})",
            lambda m: chr(int(m.group(1), 16)) if int(m.group(1), 16) < 128 else m.group(0),
            key,
        )
        if decoded == key:
            break
        key = decoded
    # Blank glyphs are not separators: pass<braille-blank>word is the
    # password key with an invisible twin, not pass_word.
    key = "".join(
        ch for ch in key
        if ch not in "\u2800\u303f\u3164\u115f\u1160\u17b4\u17b5\uffa0\ufffc\u034f"
    )
    # NFKD + drop combining marks: passwo\u0301rd (and its NFKC-composed
    # twin) is the password key, not a different spelling. Me enclosing
    # marks and Mc spacing marks (the viramas render as nothing after a
    # base letter) split a key the same way: pass<Mc-virama>word judged
    # as pass_word leaked. Stripping Mc only affects the sensitivity
    # judgement, never the stored key, and a key that becomes a
    # credential name only after stripping is a twin by construction.
    key = unicodedata.normalize("NFKD", key)
    key = "".join(
        ch for ch in key if unicodedata.category(ch) not in ("Mn", "Me", "Mc")
    )
    key = unicodedata.normalize("NFKC", key)
    has_latin = any("a" <= ch.lower() <= "z" for ch in key)
    folded = key.translate(_HOMOGLYPHS) if (has_latin or force_homoglyphs) else key
    cleaned = "".join(
        ch for ch in folded if ch.isprintable() and not ch.isspace()
    )
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cleaned)
    snake = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", snake)
    return re.sub(r"[^A-Za-z0-9\u0400-\u04ff]+", "_", snake).strip("_").lower()


def _is_normalized_sensitive(key: str) -> bool:
    if key in _BENIGN_KEYS:
        return False
    if key in SENSITIVE_KEYS or key.endswith(_SENSITIVE_SUFFIXES):
        return True
    if any(infix in key for infix in _SENSITIVE_INFIXES):
        return True
    # user_token_value / token_value, but not token_count (benign above).
    # signing_key_value & friends: *_key_value is the credential, the
    # same way api_key_value already matched via the prefix rule.
    if "_token_" in key or "_access_key_" in key or any(
            infix in key for infix in (
                "_signing_key_", "_encryption_key_", "_master_key_",
                "_secret_key_", "_session_key_", "_auth_key_")):
        return True
    # token_hash / password_hash / session_id: credential word first.
    if key.startswith(
        ("token_", "password_", "passwd_", "pwd_", "secret_", "credential_",
         "credentials_", "api_key_", "private_key_", "access_key_",
         "signing_key_", "encryption_key_", "master_key_",
         "secret_key_", "session_key_", "auth_key_",
         "session_", "auth_", "otp_", "totp_", "seed_phrase_",
         "mnemonic_", "client_assertion_", "passcode_",
         "security_code_", "card_number_", "connection_string_")
    ):
        return True
    # Digit-suffixed spellings are the same key: password1 / token2 /
    # api_key2 / my_password1 leaked verbatim (probed 2026-12-16).
    # Judge the digit-stripped base; benign bases (token_count) and
    # non-credential bases (oauth2, sha256) stay readable.
    base = key.rstrip("0123456789").rstrip("_")
    return bool(base) and base != key and _is_normalized_sensitive(base)


@lru_cache(maxsize=4096)
def _is_sensitive_key_cached(normalized_key: str) -> bool:
    key = _normalize_key(normalized_key)
    if _is_normalized_sensitive(key):
        return True
    # All-homoglyph spellings ("арі_кеу" with zero Latin letters) skip
    # the has_latin fold above so pure Russian words ("пароль") keep
    # matching in their own form; judge the force-folded form too so
    # a twin cannot bypass policy by dropping every Latin letter.
    folded = _normalize_key(normalized_key, force_homoglyphs=True)
    return folded != key and _is_normalized_sensitive(folded)


def _is_sensitive_key(normalized_key: str) -> bool:
    # Log text repeats the same keys thousands of times and each
    # judgement re-normalises twice; cache short keys (bounded, so a
    # hostile distinct-key flood only evicts). Long keys are judged
    # directly and never retained.
    if len(normalized_key) <= 256:
        return _is_sensitive_key_cached(normalized_key)
    return _is_sensitive_key_cached.__wrapped__(normalized_key)


def _redact_header_twins(text: str) -> str:
    """Redact header/phrase material whose key is a homoglyph twin.

    Judged on the folded copy; _HOMOGLYPHS is a 1:1 char map, so the
    value spans apply to the original unchanged. Cookie/passphrase/
    seed material and unknown auth schemes run to the end of the
    line; a known auth scheme keeps its label and only its value
    token is redacted, mirroring AUTH_HEADER_RE.
    """
    folded = text.translate(_HOMOGLYPHS)
    spans: list[tuple[int, int]] = []
    for match in _HEADER_TWIN_RE.finditer(folded):
        key = match.group("key").lower().replace("-", "_").replace(" ", "_")
        if key not in ("seed_phrase", "mnemonic") \
                and match.group("sepc") not in _COLON_SEPS:
            continue
        rest_start, rest_end = match.span("rest")
        if rest_start == rest_end:
            continue
        if key == "authorization":
            scheme = _KNOWN_AUTH_SCHEME_RE.match(match.group("rest"))
            if scheme:
                if REDACTED in scheme.group(3):
                    continue
                start, end = scheme.start(3), scheme.end(3)
                token = scheme.group(3)
                if len(token) >= 2 and token[0] in "\"'":
                    # Up to the token's own closing quote; what follows
                    # may only be quotes of an enclosing shell argument
                    # (curl -H 'Authorization: Bearer "<v>"').
                    close = token.find(token[0], 1)
                    if close > 0 and not token[close + 1:].strip("\"'"):
                        start, end = start + 1, start + close
                spans.append((rest_start + start, rest_start + end))
                continue
        if match.group("rest") == REDACTED:
            continue
        spans.append((rest_start, rest_end))
    if not spans:
        return text
    spans.sort()
    out: list[str] = []
    cursor = 0
    for span_start, span_end in spans:
        if span_end <= cursor:
            continue
        out.append(text[cursor:max(cursor, span_start)])
        out.append(REDACTED)
        cursor = span_end
    out.append(text[cursor:])
    return "".join(out)


_MAX_TEXT_DEPTH = 16
# Total visited nodes across one redact_value call: a shared (DAG)
# substructure is redacted at every occurrence, but exponential sharing
# must not expand without bound.
_MAX_NODES = 50_000


def redact_text(text: str | None) -> str | None:
    """Redact bounded secret-like forms before Experience persistence or hashing."""
    return _redact_text(text, depth=0)


def _redact_text(text: str | None, *, depth: int) -> str | None:
    if text is None:
        return None
    if not _isinstance_safe(text, str):
        raise TypeError(f"redact_text expects str or None, got {safe_type_name(text)}")
    if depth > _MAX_TEXT_DEPTH:
        # Benign-assignment rescans nest (x=x=x=...): fail closed instead
        # of recursing to RecursionError.
        return REDACTED
    # Plain rebuild: a str subclass's lying methods never decide content.
    try:
        text = "".join(text)
    except BaseException:
        # __class__ spoof: isinstance passed, stored content is not str.
        raise TypeError(
            f"redact_text expects str or None, got {safe_type_name(text)}"
        ) from None
    redacted = PEM_RE.sub(REDACTED, text)
    if (":" in redacted or "=" in redacted or "->" in redacted
            or _SEPARATOR_TWIN_RE.search(redacted)
            or "\\u003" in redacted.lower() or "&#" in redacted
            or "&colon;" in redacted or "&equals;" in redacted
            or "%3a" in redacted.lower() or "%3d" in redacted.lower()):
        redacted = COOKIE_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", redacted)
        redacted = PASSPHRASE_RE.sub(
            lambda m: f"{m.group(1) or m.group(2) or m.group(3)}{REDACTED}",
            redacted,
        )
        redacted = _redact_header_twins(redacted)

    def _userinfo(match: re.Match) -> str:
        user, password = match.group(2), match.group(3)
        if password is not None:
            return f"{match.group(1)}{REDACTED}@"
        if len(user) >= 16 or (
            len(user) >= 12 and any(c.isdigit() for c in user)
        ):
            return f"{match.group(1)}{REDACTED}@"
        return match.group(0)

    if "://" in redacted:
        redacted = URL_USERINFO_RE.sub(_userinfo, redacted)
    redacted = PROVIDER_RE.sub(REDACTED, redacted)
    if "$" in redacted:
        redacted = PASSWORD_HASH_RE.sub(REDACTED, redacted)

    def _auth(match: re.Match) -> str:
        if match.group("scheme"):
            return (
                f"{match.group(1)}{match.group('scheme')} "
                f"{match.group('q')}{REDACTED}{match.group('q')}"
            )
        return f"{match.group(1)}{REDACTED}"

    if ":" in redacted:
        redacted = AUTH_HEADER_RE.sub(_auth, redacted)
    redacted = BARE_BEARER_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}{REDACTED}{match.group(2)}",
        redacted)

    def _bare_basic(match: re.Match) -> str:
        value = match.group(3)
        if not any(c.isdigit() or c in "+/=" for c in value):
            return match.group(0)
        return f"{match.group(1)}{match.group(2)}{REDACTED}{match.group(2)}"

    redacted = BARE_BASIC_RE.sub(_bare_basic, redacted)
    redacted = JWT_RE.sub(REDACTED, redacted)

    def _assignment(match: re.Match) -> str:
        # Authorization was handled above with its scheme preserved;
        # re-matching it here would eat the scheme word as the value.
        if _normalize_key(match.group("key")) in (
                "authorization", "proxy_authorization"):
            return match.group(0)
        if (match.group("val") or match.group("qval")
                or match.group("qval2") or "").startswith("[REDACTED"):
            return match.group(0)
        if not _is_sensitive_key(match.group("key")):
            # A benign outer assignment must not swallow a nested secret:
            # https://host/?api_key=<v> matches as key=https first, so
            # rescan the (strictly smaller) value before returning it.
            # Values without an assignment separator cannot hide one.
            quote = match.group("vq") or match.group("vq2") or ""
            inner = (match.group("qval") if match.group("vq")
                     else match.group("qval2") if match.group("vq2")
                     else match.group("val"))
            if ("=" in inner or ":" in inner
                    or "%3d" in inner.lower() or "%3a" in inner.lower()
                    or "\\u003" in inner.lower() or "&#" in inner
                    or "&equals;" in inner or "&colon;" in inner
                    or _SEPARATOR_TWIN_RE.search(inner)):
                inner = _redact_text(inner, depth=depth + 1)
            closing = quote if match.group("vq") else ""
            return (
                f"{match.group('quote')}{match.group('key')}{match.group('quote')}"
                f"{match.group('sep')}{quote}{inner}{closing}"
            )
        quote = match.group("vq") or match.group("vq2") or ""
        closing = quote if match.group("vq") else ""
        return (
            f"{match.group('quote')}{match.group('key')}{match.group('quote')}"
            f"{match.group('sep')}{quote}{REDACTED}{closing}"
        )

    if ("=" not in redacted and ":" not in redacted
            and "->" not in redacted
            and "%3d" not in redacted.lower()
            and "%3a" not in redacted.lower()
            and "\\u003" not in redacted.lower()
            and "&#" not in redacted and "&equals;" not in redacted
            and "&colon;" not in redacted
            and not _SEPARATOR_TWIN_RE.search(redacted)):
        return redacted
    return _redact_invisible_twin_assignments(
        ASSIGNMENT_RE.sub(_assignment, redacted)
    )


# Glyphs that render as nothing (or as blank) yet are not in the
# assignment key charset: an Mc virama, an Me enclosing mark, a Cf
# format char outside the listed ranges, or an unassigned Cn point
# inside "password" ends the key match early ("word=..." is benign)
# and the value walks past. Enumerating every such range in the regex
# is brittle, so twin detection folds them out and re-judges.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) included: "pass<blank>word=<secret>" split the
# key outside the assignment charset and the value walked past unredacted.
_BLANK_GLYPHS = "\u2800\u303f\u3164\u115f\u1160\u17b4\u17b5\uffa0\ufffc\U00013441\U00013442\U0001d159"
# Fast gate: ranges verified to contain no invisible glyph (ASCII,
# Latin, Cyrillic minus its combining block, common punctuation and
# symbols). Ordinary Russian/English text skips the exact Python scan;
# anything outside these ranges gets the exact category check.
_UNSAFE_GLYPH_RE = re.compile(
    "[^\t\n\r -~\u00a1-\u00ac\u00ae-\u024f\u0400-\u0482\u048a-\u04ff"
    "\u2010-\u2027\u2030-\u205e\u20a0-\u20bf\u2190-\u21ff\u2500-\u27bf]"
)


def _is_invisible_glyph(ch: str) -> bool:
    return ch in _BLANK_GLYPHS or unicodedata.category(ch) in (
        "Mn", "Me", "Mc", "Cf", "Co", "Cn", "Cs",
    )


def _redact_invisible_twin_assignments(text: str) -> str:
    """Redact assignments whose key is split by invisible glyphs.

    The folded copy (invisible glyphs removed) is judged by the same
    ASSIGNMENT_RE and key policy; only value spans are mapped back to
    the original, so honest spelling elsewhere is untouched. Benign
    twins stay benign: token<ZWSP>_count and secret<ZWSP>ary fold to
    names the policy already allows.
    """
    if _UNSAFE_GLYPH_RE.search(text) is None:
        return text
    invisible = [i for i, ch in enumerate(text) if _is_invisible_glyph(ch)]
    if not invisible:
        return text
    parts: list[str] = []
    start = 0
    for pos in invisible:
        parts.append(text[start:pos])
        start = pos + 1
    parts.append(text[start:])
    folded = "".join(parts)
    folded_invisible = [pos - i for i, pos in enumerate(invisible)]

    def original(folded_index: int) -> int:
        return folded_index + bisect_left(folded_invisible, folded_index)

    spans: list[tuple[int, int]] = []
    for match in ASSIGNMENT_RE.finditer(folded):
        normalized = _normalize_key(match.group("key"))
        # Was the key itself split? Plain spellings were already judged
        # by the passes above with their labels preserved.
        key_split = (
            original(match.end("key")) - original(match.start("key"))
            != match.end("key") - match.start("key")
        )
        value_start = value_end = None
        for group in ("val", "qval", "qval2"):
            if match.group(group):
                value_start, value_end = match.span(group)
                break
        if value_start is None:
            continue
        sep = match.group("sep")
        to_eol = key_split and (
            normalized in ("authorization", "cookie", "set_cookie",
                           "seed_phrase", "mnemonic")
            or (normalized in ("password", "passwd", "passphrase",
                               "\u043f\u0430\u0440\u043e\u043b\u044c")
                and any(c in sep for c in _COLON_SEPS))
        )
        if to_eol:
            # Phrase/header/cookie material runs to the end of the line,
            # mirroring PASSPHRASE_RE / AUTH_HEADER_RE / COOKIE_RE.
            newline = folded.find("\n", value_start)
            value_end = len(folded) if newline < 0 else newline
        elif not _is_sensitive_key(match.group("key")):
            continue
        spans.append((original(value_start), original(value_end)))
    if not spans:
        return text
    spans.sort()
    out: list[str] = []
    cursor = 0
    for span_start, span_end in spans:
        if span_end <= cursor:
            continue
        out.append(text[cursor:max(cursor, span_start)])
        out.append(REDACTED)
        cursor = span_end
    out.append(text[cursor:])
    return "".join(out)


def _key_text(item_key: Any) -> str | None:
    """One captured plain-text form of a dict key, or None if unprintable.

    Captured once and reused for both the output key and the sensitivity
    decision: a key whose __str__ flips between calls, or a str subclass
    whose __str__ lies about its stored content, must not split them.
    """
    if _isinstance_safe(item_key, str):
        try:
            return "".join(item_key)
        except BaseException:
            return None
    if item_key is None or type(item_key) in (int, float, bool):
        return str(item_key)
    try:
        return str(item_key)
    except BaseException:
        # Hostile __str__ raising BaseException must not leak its
        # secret through the redactor: unprintable key, fail closed.
        return None


def redact_value(value: Any, *, key: str | None = None) -> Any:
    """Apply the single bounded Experience redaction policy recursively.

    Containers are bounded: cycles become ``[CYCLE]``, nesting past
    ``_MAX_DEPTH`` becomes ``[TOO_DEEP]``, total visited nodes past
    ``_MAX_NODES`` become ``[TRUNCATED]`` (shared DAG substructures
    cannot expand exponentially), and non-finite floats become ``None``
    so no persisted JSON can carry NaN/Infinity. Sets and bytes keep
    their type (redacted inside) so JSON encoding downstream still
    fails closed on them instead of silently coercing.
    """
    budget = [_MAX_NODES]
    return _redact_value(value, key=key, depth=0, path=frozenset(), budget=budget)


def _redact_value(
    value: Any, *, key: Any, depth: int, path: frozenset, budget: list
) -> Any:
    if budget[0] <= 0:
        return TRUNCATED
    budget[0] -= 1
    if key is not None:
        key_text = _key_text(key)
        if key_text is None or _is_sensitive_key(key_text):
            return REDACTED
    if _isinstance_safe(value, dict):
        if id(value) in path:
            return CYCLE
        if depth >= _MAX_DEPTH:
            return TOO_DEEP
        inner = path | {id(value)}
        out: dict[str, Any] = {}
        # Base-class items: a dict subclass's lying items() must not
        # invent or hide entries relative to its stored content.
        try:
            dict_items = dict.items(value)
        except BaseException:
            return REDACTED  # __class__ spoof, not a stored dict
        for index, (item_key, item_value) in enumerate(dict_items):
            if index >= _MAX_ITEMS:
                out[TRUNCATED] = TRUNCATED
                break
            # The key itself may carry a secret ("TOKEN=<v>" as a key);
            # str() collisions ({1: .., "1": ..}) keep the first entry
            # instead of silently overwriting it.
            captured = _key_text(item_key)
            if captured is None:
                clean_key = "[UNPRINTABLE_KEY]"
                if clean_key in out:
                    continue
                out[clean_key] = REDACTED
                continue
            clean_key = redact_text(captured) or ""
            if clean_key in out:
                continue
            out[clean_key] = _redact_value(
                item_value, key=captured, depth=depth + 1, path=inner,
                budget=budget,
            )
        return out
    if _isinstance_safe(value, (list, tuple)):
        if id(value) in path:
            return CYCLE
        if depth >= _MAX_DEPTH:
            return TOO_DEEP
        inner = path | {id(value)}
        # Base-class slice: a subclass __getitem__ must not invent items.
        base = list if _isinstance_safe(value, list) else tuple
        try:
            items = base.__getitem__(value, slice(None, _MAX_ITEMS))
            total_items = base.__len__(value)
        except BaseException:
            return REDACTED  # __class__ spoof, not a stored sequence
        out_list = [
            _redact_value(item, key=None, depth=depth + 1, path=inner,
                          budget=budget)
            for item in items
        ]
        if total_items > _MAX_ITEMS:
            out_list.append(TRUNCATED)
        return out_list
    if _isinstance_safe(value, (set, frozenset)):
        if id(value) in path:
            return CYCLE
        if depth >= _MAX_DEPTH:
            return TOO_DEEP
        inner = path | {id(value)}
        base = frozenset if _isinstance_safe(value, frozenset) else set
        try:
            set_items = base.__iter__(value)
        except BaseException:
            return REDACTED  # __class__ spoof, not a stored set
        collected = []
        for item in set_items:
            if len(collected) >= _MAX_ITEMS:
                collected.append(TRUNCATED)
                break
            collected.append(
                _redact_value(item, key=None, depth=depth + 1, path=inner,
                              budget=budget)
            )
        return base(collected)
    if _isinstance_safe(value, (bytes, bytearray)):
        try:
            # bytes(spoof) would call hostile __bytes__; base-class
            # extraction only, fail closed on a __class__ spoof.
            raw = (bytes(memoryview(value))
                   if _isinstance_safe(value, bytearray)
                   else bytes.__getitem__(value, slice(None)))
        except BaseException:
            return REDACTED.encode("utf-8")
        redacted = redact_text(raw.decode("utf-8", errors="replace"))
        return redacted.encode("utf-8")
    if _isinstance_safe(value, str):
        try:
            return redact_text(value)
        except BaseException:
            return REDACTED  # __class__ spoof, not stored str
    if _isinstance_safe(value, float):
        try:
            plain = float.__float__(value)
        except BaseException:
            return REDACTED
        return plain if math.isfinite(plain) else None
    if type(value) is not int and _isinstance_safe(value, int) and not _isinstance_safe(value, bool):
        try:
            return int.__int__(value)
        except BaseException:
            return REDACTED
    return value
