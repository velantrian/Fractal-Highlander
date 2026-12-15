"""Single-tenant instance identity helpers.

Fractal Memory is a local single-owner service. API/MCP callers may not switch
user identity per request; the configured instance owner is authoritative.
"""

import hmac
import os
import unicodedata

from core.text_utils import is_mixed_script_identifier

MAX_USER_ID_CHARS = 128


def get_instance_user_id() -> str:
    raw = os.getenv("FRACTAL_USER_ID")
    if raw is None:
        return "velan"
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
    if len(user_id) > MAX_USER_ID_CHARS or any(
        unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        or char.isspace()
        for char in user_id
    ) or is_mixed_script_identifier(user_id):
        raise RuntimeError(
            "FRACTAL_USER_ID must be a single-line id of at most "
            f"{MAX_USER_ID_CHARS} characters"
        )
    return user_id


def require_instance_user_id(requested_user_id: str) -> str:
    configured = get_instance_user_id()
    # Never echo the requested id back: it is caller-controlled text and the
    # error message ends up in logs/responses (log forging, id probing).
    try:
        requested_bytes = (
            requested_user_id.encode("utf-8")
            if isinstance(requested_user_id, str) else b""
        )
    except UnicodeEncodeError:
        requested_bytes = b""
    if not isinstance(requested_user_id, str) or not hmac.compare_digest(
        requested_bytes, configured.encode("utf-8")
    ):
        raise PermissionError(
            "requested user_id is not allowed for this single-tenant instance"
        )
    return configured
