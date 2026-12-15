"""Exact-UUID author-edge attachment; failures are never silently accepted."""

import logging
import unicodedata

from core.graphiti_client import get_graphiti_client

logger = logging.getLogger(__name__)

_MAX_ID_CHARS = 512


def _clean_id(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("episode_uuid and user_id are required for authorship")
    if len(cleaned) > _MAX_ID_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_ID_CHARS} characters")
    # Cc/Cf/Cs: bidi overrides, zero-width marks and lone surrogates would
    # mint a visually identical but distinct author/episode identity.
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in cleaned):
        raise ValueError(f"{field} must not contain control characters")
    # An id is one token: internal whitespace ("own er") is a look-alike of
    # a different identity, never a legitimate episode uuid or user id.
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field} must not contain whitespace")
    # Mixed Cyrillic/Latin letters are the homoglyph channel ("ownеr" with
    # a Cyrillic е reads as "owner" but is a different author). Single-
    # script ids in either alphabet stay legitimate.
    has_cyrillic = any("\u0400" <= ch <= "\u04ff" for ch in cleaned)
    has_latin = any(ch.isascii() and ch.isalpha() for ch in cleaned)
    if has_cyrillic and has_latin:
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return cleaned


async def attach_author(episode_uuid: str, user_id: str) -> None:
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    user_id = _clean_id(user_id, "user_id")
    graphiti = await get_graphiti_client().ensure_ready()
    # Match the episode first and require exactly one: merging the User
    # first would leave an orphan author node behind on every failed
    # attach, and a duplicated episode uuid must not collect the edge on
    # every copy. The episode must also be visible (not deleted or
    # erasure-quarantined: authorship must not resurrect erased memory),
    # must not already belong to a different author (a second AUTHORED
    # edge would make lineage ambiguous; re-attaching the same author
    # stays idempotent), and the author identity must not be duplicated
    # across several User nodes (MERGE would pick one arbitrarily).
    result = await graphiti.driver.execute_query(
        """
        MATCH (e:Episodic {uuid:$episode_uuid})
        WITH collect(e) AS episodes
        WHERE size(episodes) = 1
        WITH episodes[0] AS e
        WHERE coalesce(e.deleted, false) = false
          AND coalesce(e.erasure_quarantined, false) = false
        OPTIONAL MATCH (other:User)-[:AUTHORED]->(e)
        WITH e, collect(other) AS authors
        WHERE all(o IN authors WHERE o.user_id = $user_id)
        OPTIONAL MATCH (existing:User {user_id:$user_id})
        WITH e, collect(existing) AS users
        WHERE size(users) <= 1
        MERGE (u:User {user_id:$user_id})
        MERGE (u)-[:AUTHORED]->(e)
        RETURN e.uuid AS uuid
        """,
        user_id=user_id,
        episode_uuid=episode_uuid,
    )
    if not result.records:
        raise LookupError(
            "authorship target episode missing or ambiguous, erased or "
            f"quarantined, or already authored by another user: {episode_uuid}"
        )
    logger.info("Attached author to episode %s", episode_uuid)
