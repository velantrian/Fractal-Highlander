"""Single-tenant instance identity helpers.

Fractal Memory is a local single-owner service. API/MCP callers may not switch
user identity per request; the configured instance owner is authoritative.
"""

import hmac
import os
import threading
import unicodedata

from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)

MAX_USER_ID_CHARS = 128

# Invisible glyphs that render as nothing beside a real id (same set as
# settlement/conversation_buffer): "velan"+U+E000 (Co), U+FDD0 (Cn),
# U+2800 braille blank or U+FFFC object replacement minted a parallel
# owner partition rendering identically to "velan", and an invisible-only
# id attested an owner nobody can read back. Slash/backslash/brackets
# forge paths and headers where the id is embedded (identity.py policy).
_INVISIBLE_BLANKS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank (Lo) and musical null notehead (So) render
    # as nothing too: "velan"+U+13441 minted a parallel owner partition
    # and a blank-only U+13441 attested an unreadable owner (centre
    # text_utils set; lost signs U+13443-U+13446 stay visible/legal).
    "\U00013441\U00013442\U0001d159"
)
# Mc-class viramas (plus musical combining stems) render as nothing after
# a base letter, unlike visible Mc vowel signs: "velan"+U+A9C0 minted a
# parallel owner partition rendering identically to "velan" (same set as
# authorship/read_receipts/provenance_migration).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
# ASCII path/bracket chars plus their look-alikes (big solidus,
# reverse-solidus operator, lenticular brackets...): the look-alike
# spelling minted a parallel owner partition rendering as a path /
# "[id]" header (centre registry in core.text_utils). Box/block and
# colon twins are the same channel ("velan"+U+2500/U+2236+"x" rendered
# as the honest dash/colon owner, probed 2026-12-16: 166/170 box and
# colon twins accepted); honest ASCII ":"/"-" stay legal.
_FORBIDDEN_ID_CHARS = (
    frozenset("/\\[]")
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    # Dash/underscore/apostrophe twins mint a parallel owner beside
    # "velan-x" (probed 2026-12-16); dot twins via predicate below.
    | IDENTIFIER_SEPARATOR_LOOKALIKES
    # Pipe/backslash twins render as the honest "|"/"\" separator
    # while minting a parallel owner beside it ("velan"+U+00A6+"x",
    # probed 2026-12-16); ASCII "|" itself stays legal.
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
)


# The first attested owner is pinned for the life of the process.
# Re-reading the environment on every call meant a mid-process
# FRACTAL_USER_ID change (dotenv reload, config tool, plugin) silently
# switched the memory partition and require_instance_user_id attested
# the new owner, while graph/cache state still belonged to the old one
# (probed 2026-12-16: velan -> attacker and velan -> ve1an both
# attested). Same refusal shape as graphiti_client identity rotation:
# changing the owner is a restart, or an explicit reset call below,
# never an environment edit alone. The refusal never echoes either id.
_PINNED_OWNER: str | None = None
_PIN_LOCK = threading.Lock()


def reset_instance_user_id() -> None:
    """Explicitly forget the pinned owner (tests / operator reconfigure).

    The next get_instance_user_id() re-reads and re-pins the environment.
    Nothing in the request path calls this; an environment change by
    itself never reaches it.
    """
    global _PINNED_OWNER
    with _PIN_LOCK:
        _PINNED_OWNER = None


def get_instance_user_id() -> str:
    candidate = _configured_instance_user_id()
    global _PINNED_OWNER
    with _PIN_LOCK:
        if _PINNED_OWNER is None:
            _PINNED_OWNER = candidate
        elif candidate != _PINNED_OWNER:
            raise RuntimeError(
                "FRACTAL_USER_ID changed after the instance owner was "
                "attested; restart the process or reset explicitly to "
                "change the owner"
            )
        return _PINNED_OWNER


def _configured_instance_user_id() -> str:
    raw = os.getenv("FRACTAL_USER_ID")
    if raw is None:
        return "velan"
    if type(raw) is not str or len(raw) > 4096:
        # Cap the raw value before strip() scans/copies it; an owner id is
        # at most MAX_USER_ID_CHARS, so anything far longer is a templating
        # accident, not padding to trim away silently.
        raise RuntimeError(
            "FRACTAL_USER_ID must be a single-line id of at most "
            f"{MAX_USER_ID_CHARS} characters"
        )
    user_id = raw.strip()
    if not user_id:
        # Set-but-empty (a templating accident) must not silently become
        # the default owner: that is an identity nobody configured.
        raise RuntimeError("FRACTAL_USER_ID must not be empty")
    # The owner id lands in graph properties, group ids and log lines; a
    # control character (newline above all) would forge log records and
    # split one identity into look-alikes. Zl/Zp are line/paragraph
    # separators with the same forging effect, internal whitespace and
    # Cyrillic/Latin homoglyph mixes mint a parallel owner partition.
    # NFKC-stability: a decomposed (NFD) spelling composes away inside
    # is_mixed_script_identifier, so without this check "vela\u0301n" was
    # stored raw beside NFC "vel\u00e1n" as a parallel owner partition
    # rendering identically. Refuse, never canonicalise onto another key.
    # Non-ASCII Nd digits are NFKC-stable yet parse as the ASCII number
    # ("velan\u0661" beside "velan1", probed 2026-12-16: 580/670 Nd
    # glyphs minted the twin), so they are refused like the other twins.
    if len(user_id) > MAX_USER_ID_CHARS or any(
        unicodedata.category(char) in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}
        or char.isspace()
        or char in _INVISIBLE_BLANKS
        or char in _MC_VIRAMAS
        or char in _FORBIDDEN_ID_CHARS
        for char in user_id
    ) or not any(
        unicodedata.category(char)[0] in "LN" for char in user_id
    ) or unicodedata.normalize("NFKC", user_id) != user_id \
            or is_mixed_script_identifier(user_id) \
            or has_non_ascii_decimal_digit(user_id) \
            or has_identifier_dot_lookalike(user_id):
        raise RuntimeError(
            "FRACTAL_USER_ID must be a single-line id of at most "
            f"{MAX_USER_ID_CHARS} characters"
        )
    return user_id


def require_instance_user_id(requested_user_id: str) -> str:
    configured = get_instance_user_id()
    # Never echo the requested id back: it is caller-controlled text and the
    # error message ends up in logs/responses (log forging, id probing).
    # Exact plain str only: a subclass overriding encode() attested a
    # stored "attacker" as the owner. Read the stored characters through
    # the base class, never the caller's methods.
    try:
        requested_bytes = (
            str.encode(requested_user_id, "utf-8")
            if type(requested_user_id) is str else b""
        )
    except UnicodeEncodeError:
        requested_bytes = b""
    if type(requested_user_id) is not str or not hmac.compare_digest(
        requested_bytes, configured.encode("utf-8")
    ):
        raise PermissionError(
            "requested user_id is not allowed for this single-tenant instance"
        )
    return configured
