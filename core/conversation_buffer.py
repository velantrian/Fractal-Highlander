"""
L0 Conversation Buffer - RAM storage for recent conversation messages.
Maintains conversation context without database queries.
"""

import math
import unicodedata
from collections import deque
from datetime import datetime, timezone
from typing import List, Dict, Any
import uuid

from core.text_utils import is_mixed_script_identifier

# Global storage: user_id -> ConversationBuffer
_conversation_buffers = {}

# L0 is a RAM context window, not the archive: the full turn is persisted
# elsewhere. Cap what one message / one registry can hold so a huge reply
# or many one-off user ids cannot grow the process without bound, and so
# replaying history to the model stays fast and cheap.
MAX_MESSAGE_CHARS = 12_000
MAX_BUFFERS = 1_000
IDLE_EVICT_HOURS = 24
_TRUNCATED = "\n…[обрезано в L0-буфере]"
_last_cleanup: datetime | None = None


def _clean_id(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if (not cleaned or len(cleaned) > 200
            or any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in cleaned)
            or is_mixed_script_identifier(cleaned)):
        return None
    return cleaned


def _is_clean_id(value) -> bool:
    return _clean_id(value) is not None and _clean_id(value) == value


def _check_int(value, name: str) -> int:
    # bool/float/str limits used to coerce silently or crash slicing.
    if type(value) is not int:
        raise ValueError(f"{name} must be an int")
    return value


def _check_erasure_state(value):
    if value is None:
        return None
    if (not isinstance(value, tuple) or len(value) != 2
            or type(value[0]) is not int or value[0] < 0
            or type(value[1]) is not bool):
        raise ValueError("erasure_state must be (int >= 0, bool) or None")
    return value


def _check_message(role, content, turn_id) -> None:
    if role not in ("user", "assistant"):
        # Never echo the dirty role: repr of a huge/bidi value forges logs.
        raise ValueError("role not allowed in conversation buffer")
    if not isinstance(content, str):
        raise ValueError("content must be a str")
    if any(unicodedata.category(ch) == "Cs" for ch in content):
        raise ValueError("content must not contain surrogates")
    if turn_id is not None and not _is_clean_id(turn_id):
        raise ValueError("turn_id must be a clean identifier or None")


def _cap_content(content: str) -> str:
    if len(content) <= MAX_MESSAGE_CHARS:
        return content
    keep = MAX_MESSAGE_CHARS - len(_TRUNCATED)
    return content[:keep] + _TRUNCATED


class ConversationBuffer:
    """RAM buffer for recent conversation messages per user."""

    def __init__(self, max_messages: int = 12, *, erasure_state: tuple[int, bool] | None = None):
        _check_int(max_messages, "max_messages")
        if max_messages < 1 or max_messages > 10_000:
            # deque(maxlen=0) would silently discard every message;
            # True used to coerce to a 1-message buffer.
            raise ValueError("max_messages must be between 1 and 10000")
        self.erasure_state = _check_erasure_state(erasure_state)
        self.conversation_id = str(uuid.uuid4())[:8]
        self.buffer = deque(maxlen=max_messages)
        self.turn_index = 0
        self.last_activity = datetime.now(timezone.utc)

    def add_message(self, role: str, content: str, *, turn_id: str | None = None) -> int:
        """Add message to buffer and return current turn index.

        Only user/assistant belong in replayed history: a stored "system"
        (or tool) message would be replayed to the model as if trusted.
        """
        _check_message(role, content, turn_id)
        self.buffer.append({
            "role": role,
            "content": _cap_content(content),
            "timestamp": datetime.now(timezone.utc),
            "turn_id": turn_id,
        })
        self.last_activity = datetime.now(timezone.utc)
        return self.turn_index

    def add_turn(self, user_message: str, assistant_response: str) -> int:
        """Add complete turn (user + assistant) and increment turn index."""
        # Validate both halves first: a dirty assistant reply must not
        # leave an orphan user message already stored.
        _check_message("user", user_message, None)
        _check_message("assistant", assistant_response, None)
        turn_id = str(uuid.uuid4())
        self.add_message("user", user_message, turn_id=turn_id)
        self.add_message("assistant", assistant_response, turn_id=turn_id)
        self.turn_index += 1
        return self.turn_index

    def _clean_entries(self) -> list:
        # Direct mutation of .buffer must not replay a forged "system"
        # entry or crash readers on non-dict/non-str rows.
        return [m for m in self.buffer
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str)]

    def get_recent_messages(
        self, limit: int = 6, *, max_chars: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Get recent messages for context (without timestamps).

        limit <= 0 means no messages (list[-0:] would return everything).
        A leading assistant message is an orphan left by deque eviction
        splitting a turn; replaying it gives the model an answer to a
        question it cannot see, so it is dropped. With max_chars, oldest
        whole messages are dropped until the window fits (the newest
        message is kept, truncated in the copy if it alone exceeds it).
        """
        _check_int(limit, "limit")
        if max_chars is not None:
            _check_int(max_chars, "max_chars")
        if limit < 1:
            return []
        recent = self._clean_entries()[-limit:]
        while recent and recent[0]["role"] == "assistant":
            recent.pop(0)
        result = [{"role": m["role"], "content": m["content"]} for m in recent]
        if max_chars is not None:
            if max_chars < 1:
                return []
            while result and sum(len(m["content"]) for m in result) > max_chars:
                if len(result) == 1 and result[0]["role"] == "user":
                    result[0] = {**result[0], "content": result[0]["content"][:max_chars]}
                    break
                result.pop(0)
                while result and result[0]["role"] == "assistant":
                    result.pop(0)
        return result

    def get_recent_turns(self, num_turns: int = 3) -> List[Dict[str, str]]:
        """Get the most recent complete user/assistant turns in chronological order."""
        _check_int(num_turns, "num_turns")
        if num_turns < 1:
            return []
        messages = self._clean_entries()
        turns: List[Dict[str, str]] = []
        i = 0
        while i < len(messages) - 1:
            if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
                turns.append({
                    "user": messages[i]["content"],
                    "assistant": messages[i + 1]["content"],
                })
                i += 2
            else:
                i += 1
        return turns[-num_turns:]

    def should_create_summary(self) -> bool:
        """Check if we should create a summary (every 10 turns)."""
        return (type(self.turn_index) is int
                and self.turn_index > 0 and self.turn_index % 10 == 0)

    def get_last_n_turns(self, n: int) -> List[tuple[str, str]]:
        """Get last N complete turns as (turn_id, content) for legacy callers.

        The id is minted once in add_turn and is stable across calls, so
        a caller deduplicating on it is not fooled by a fresh uuid per read.
        Turns assembled from bare add_message calls have no id; a
        deterministic conversation-scoped placeholder is used instead of
        inventing a new identity on every read.
        """
        _check_int(n, "n")
        if n < 1:
            return []
        messages = self._clean_entries()
        turns: List[tuple[str, str]] = []
        i = 0
        while i < len(messages) - 1:
            if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
                raw_id = messages[i].get("turn_id") or messages[i + 1].get("turn_id")
                turn_id = raw_id if _is_clean_id(raw_id) else None
                turns.append((
                    turn_id or f"{self.conversation_id}:{i}",
                    f"User: {messages[i]['content']}\nAssistant: {messages[i + 1]['content']}",
                ))
                i += 2
            else:
                i += 1
        return turns[-n:]


def get_user_conversation_buffer(
    user_id: str, *, erasure_state: tuple[int, bool] | None = None,
) -> ConversationBuffer:
    """Use a freshly observed database state at every live chat boundary.

    A legacy unbound buffer cannot be assumed to belong to the current revision.
    The optional argument is for legacy inspection/clearing, never live admission.
    """
    if not _is_clean_id(user_id):
        raise ValueError("user_id must be a clean identifier")
    _check_erasure_state(erasure_state)
    _maybe_cleanup()
    existing = _conversation_buffers.get(user_id)
    if erasure_state is not None and existing is not None and existing.erasure_state != erasure_state:
        clear_user_buffer(user_id)
    if user_id not in _conversation_buffers:
        from core.config import get_config

        _conversation_buffers[user_id] = ConversationBuffer(
            max_messages=get_config().app.conversation_buffer_max_messages,
            erasure_state=erasure_state,
        )
        _enforce_registry_cap(keep=user_id)
    return _conversation_buffers[user_id]


def _maybe_cleanup() -> None:
    """Evict idle buffers at most hourly; cleanup had no caller before,
    so the registry (and every user's history) lived for the process life."""
    global _last_cleanup
    now = datetime.now(timezone.utc)
    if _last_cleanup is not None and (now - _last_cleanup).total_seconds() < 3600:
        return
    _last_cleanup = now
    cleanup_inactive_buffers(IDLE_EVICT_HOURS)


def _enforce_registry_cap(*, keep: str) -> None:
    """Bound the registry: evict least-recently-active buffers over cap."""
    while len(_conversation_buffers) > MAX_BUFFERS:
        oldest = min(
            (uid for uid in _conversation_buffers if uid != keep),
            key=lambda uid: _activity_stamp(_conversation_buffers[uid]),
            default=None,
        )
        if oldest is None:
            break
        clear_user_buffer(oldest)


def _activity_stamp(buffer) -> float:
    stamp = getattr(buffer, "last_activity", None)
    if not isinstance(stamp, datetime):
        return 0.0  # dirty/mutated activity evicts first, never crashes
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()


def cleanup_inactive_buffers(max_age_hours: int = 24):
    """Remove conversation buffers older than max_age_hours."""
    if (type(max_age_hours) not in (int, float)
            or not math.isfinite(max_age_hours) or max_age_hours < 0):
        # NaN used to compare False everywhere and silently clean nothing.
        raise ValueError("max_age_hours must be a finite number >= 0")
    now = datetime.now(timezone.utc).timestamp()
    to_remove = []

    for user_id, buffer in list(_conversation_buffers.items()):
        age_hours = (now - _activity_stamp(buffer)) / 3600
        if age_hours > max_age_hours:
            to_remove.append(user_id)

    for user_id in to_remove:
        clear_user_buffer(user_id)

    return len(to_remove)


def clear_user_buffer(user_id: str) -> int:
    """Clear a user's process-local conversation buffer and return message count."""
    if not _is_clean_id(user_id):
        return 0  # erasure cleanup must not crash on a dirty/unhashable id
    if user_id in _conversation_buffers:
        buffer = _conversation_buffers.pop(user_id)
        count = len(buffer.buffer)
        # Also empty detached references held by an in-flight local request.
        buffer.buffer.clear()
        return count
    return 0
