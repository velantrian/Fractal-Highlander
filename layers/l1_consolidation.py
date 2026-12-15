import asyncio
import hashlib
import math
import unicodedata
from datetime import datetime, timedelta, timezone

from core import get_graphiti_client
from core.config import get_config
from core.datetime_utils import normalize_dt
from core.instance import get_instance_user_id
from core.memory_ops import MemoryOps
from core.text_utils import is_mixed_script_identifier

# A century of hours is already "all recent context"; anything larger is a
# caller bug (or nan/inf/bool garbage) and must fail as ValueError, not as
# OverflowError/TypeError deep inside timedelta (DA, 2026-12-15).
MAX_HOURS_BACK = 24 * 365 * 100

_MAX_TEXT = 10_000
_MAX_ID = 512
_MAX_SCAN = 10_000
# Rendered context lines and the search query must not carry bidi/control
# spoofing; surrogates must not reach downstream encoders either.
_INVISIBLE = ("Cc", "Cf", "Cs", "Zl", "Zp")
# Look-alike letters folded only inside the dedupe key, so a Cyrillic/Greek
# twin of an episode id ("а1" for "a1") collapses into the original
# instead of rendering as a second recent fact. Pure-script ids that do
# not collide with an earlier row are unaffected.
_CONFUSABLE_FOLD = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "к": "k", "м": "m", "н": "h", "в": "b", "т": "t", "і": "i", "ј": "j",
    "ѕ": "s", "һ": "h", "α": "a", "ο": "o", "ρ": "p", "τ": "t", "υ": "u",
    "χ": "x", "κ": "k", "ν": "v", "ε": "e", "ι": "i", "ա": "a", "օ": "o",
})


def _validate_hours_back(hours_back) -> float:
    if isinstance(hours_back, bool) or not isinstance(hours_back, (int, float)):
        raise ValueError("hours_back must be a number of hours")
    hours = float(hours_back)
    if not math.isfinite(hours) or not 1 <= hours <= MAX_HOURS_BACK:
        raise ValueError(f"hours_back must be within [1, {MAX_HOURS_BACK}]")
    return hours


def _plain_capped(value, cap: int) -> str | None:
    """Plain-str copy of at most ``cap`` chars, or None for non-strings.

    ``str.__getitem__`` bypasses subclass overrides, so a str subclass
    cannot forge the query or the rendered episode text, and the cap is
    applied before any scanning of a huge string.
    """
    if not isinstance(value, str):
        return None
    return str.__getitem__(value, slice(0, cap))


def _inert(text: str) -> str:
    return "".join(
        " " if unicodedata.category(ch) in _INVISIBLE else ch for ch in text
    )


def _episode_text(episode: dict) -> str:
    for field in ("content", "name"):
        plain = _plain_capped(dict.get(episode, field), _MAX_TEXT)
        if plain is None:
            continue
        collapsed = " ".join(_inert(plain).split())
        if collapsed:
            return collapsed
        # Invisible-only content is not text; fall through to the name
        # instead of rendering an empty line that crowds out real context.
    return ""


def _allowed_group_ids() -> set:
    """Configured memory group ids; empty when config is unreadable.

    Search already binds each scope to one group, but a row that still
    carries a foreign group_id must not be delivered as recent context
    (same revalidation pattern as knowledge/retrieval). Rows without a
    group_id keep the legacy behaviour: the scoped search vouched for
    them. Group names alone do not separate users sharing one instance;
    that boundary stays with the instance user id.
    """
    try:
        memory = get_config().memory
        groups = (
            memory.personal_group_id,
            memory.project_group_id,
            memory.knowledge_group_id,
            memory.experience_group_id,
        )
    except Exception:
        return set()
    return {g for g in groups if type(g) is str and g.strip()}


async def get_l1_context(graphiti, user_context: str, hours_back: int = 24) -> str:
    """Return recent episodic context using the canonical scoped retrieval service."""
    hours = _validate_hours_back(hours_back)
    plain_context = _plain_capped(user_context, _MAX_TEXT)
    if plain_context is None or not _inert(plain_context).strip():
        raise ValueError("user_context must be a non-empty string")
    query = _inert(plain_context).strip()

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)
    # Small clock-skew allowance; a forged/future timestamp must not
    # permanently dominate "recent" context.
    latest = now + timedelta(minutes=5)
    result = await MemoryOps(graphiti, get_instance_user_id()).search_memory(
        query,
        limit=20,
        include_episodes=True,
        include_entities=False,
    )

    try:
        episodes = result.episodes
    except Exception:
        episodes = []
    if episodes is None or isinstance(episodes, (str, bytes, dict)):
        episodes = []

    allowed_groups = _allowed_group_ids()
    recent = []
    seen: set = set()
    try:
        iterator = iter(episodes)
    except Exception:
        iterator = iter(())
    for _ in range(_MAX_SCAN):  # bounded scan of driver rows
        try:
            episode = next(iterator)
        except StopIteration:
            break
        except Exception:
            # A driver iterator dying mid-stream must not sink the whole
            # context; what was already collected stays honestly usable.
            break
        # Exact dict only: a dict subclass could forge uuid/content/
        # created_at through an overridden get().
        if type(episode) is not dict:
            continue
        group_id = dict.get(episode, "group_id")
        if group_id is not None and (
            type(group_id) is not str or group_id not in allowed_groups
        ):
            continue
        timestamp = normalize_dt(dict.get(episode, "created_at"))
        if timestamp is None or not cutoff <= timestamp <= latest:
            continue
        text = _episode_text(episode)
        if not text:
            continue
        ep_id = None
        for field in ("uuid", "id"):
            candidate = dict.get(episode, field)
            if isinstance(candidate, str) and candidate.strip():
                ep_id = candidate
                break
        if ep_id is not None:
            # An unbounded id was casefolded/scanned whole and stored in
            # the seen-set: 2000 rows of 100k ids took ~32s. Identity
            # beyond the cap is malformed, not context.
            if len(ep_id) > _MAX_ID:
                continue
            # Padded/case/invisible variants are one episode, not two.
            key = "".join(
                ch
                for ch in str.__getitem__(ep_id, slice(None)).strip().casefold()
                if unicodedata.category(ch) not in _INVISIBLE
            )
            if not key:
                continue
            # A mixed-script id (Latin a + Cyrillic а) is a homoglyph
            # twin of a real episode, never a second recent fact.
            if is_mixed_script_identifier(key):
                continue
            dedupe_key = ("id", key.translate(_CONFUSABLE_FOLD))
        else:
            # No identity: identical repeats are noise, not corroboration.
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            dedupe_key = ("text", timestamp.isoformat(), digest)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        recent.append((timestamp, text))

    # Clock-skew allowance admits near-future rows, but they must not
    # outrank genuinely newest episodes: present rows first (newest to
    # oldest), skew-future rows only after them.
    recent.sort(key=lambda item: (item[0] <= now, item[0]), reverse=True)
    label = int(hours) if hours == int(hours) else hours
    lines = [f"📋 L1 Recent Context (last {label}h):", ""]
    if not recent:
        lines.append("No recent matching episodes found.")
        return "\n".join(lines)

    for timestamp, text in recent[:10]:
        if len(text) > 320:
            text = text[:317] + "..."
        lines.append(f"• {timestamp.isoformat()} — {text}")

    return "\n".join(lines)


async def test_l1():
    graphiti = await get_graphiti_client().ensure_ready()
    print(await get_l1_context(graphiti, "Fractal Memory development", hours_back=48))


if __name__ == "__main__":
    asyncio.run(test_l1())
