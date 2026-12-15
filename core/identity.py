"""User <-> person identity link, scoped and never silently dropped.

The person entity is matched on (name, group_id): a same-named entity in
the knowledge/project partition must never become someone's identity.
Failures raise instead of returning the same None as success, and there
is no default person name — a caller that does not know who the user is
must not label them as somebody else.
"""

from __future__ import annotations

import logging
import unicodedata
from typing import Any, Optional

from core.graphiti_client import get_graphiti_client
from core.text_utils import is_mixed_script_identifier

logger = logging.getLogger(__name__)

_MAX_LABEL_CHARS = 200
# Raw cap before strip: a multi-megabyte padding shell around a short
# label is refused, not scanned; small honest padding still works.
_MAX_RAW_CHARS = 1024


def _plain(value: Any) -> Optional[str]:
    """Rebuild a str without subclass hooks (lying strip/len/format).

    Length is read through the base class first, so an oversized value
    is refused before any copy is made.
    """
    if not isinstance(value, str):
        return None
    if str.__len__(value) > _MAX_RAW_CHARS:
        return None
    return str.__getitem__(value, slice(None))


def _clean_label(value: Any, field: str) -> str:
    plain = _plain(value)
    if plain is None:
        raise ValueError(f"{field} is required for identity")
    # Canonical form first: NFD/fullwidth twins must land on the same
    # identity instead of minting a parallel person/user partition.
    cleaned = unicodedata.normalize("NFKC", plain).strip()
    if not cleaned or len(cleaned) > _MAX_LABEL_CHARS:
        raise ValueError(f"{field} is required for identity")
    if any(
        unicodedata.category(ch).startswith("C")
        or unicodedata.category(ch) in ("Zl", "Zp")
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain control characters")
    if field != "person_name":
        # Identifiers are compact: internal whitespace (incl. NBSP, which
        # NFKC folds to a plain space) would mint a look-alike partition.
        if any(ch.isspace() for ch in cleaned):
            raise ValueError(f"{field} must not contain whitespace")
        if is_mixed_script_identifier(cleaned):
            raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return cleaned


def _record_field(record: Any, key: str) -> Any:
    """Read one driver-record field without dict-subclass forgery.

    Plain dicts and dict subclasses are read through the base class;
    real driver Record objects keep their own ``get`` (their values are
    still exact-type validated by the caller).
    """
    if isinstance(record, dict):
        return dict.get(record, key)
    getter = getattr(record, "get", None)
    if not callable(getter):
        return None
    return getter(key)


def _validated_link_facts(result: Any) -> tuple[int, int, str]:
    """Exact-validate the single link record; never attest a guess.

    A fractional/negative/string/None count, a missing or dirty uuid,
    zero or several records are an inconsistent driver answer, not a
    successful link (``int(0.9) == 0`` used to hide a real conflict).
    """
    records = getattr(result, "records", None)
    if type(records) not in (list, tuple) or len(records) != 1:
        raise LookupError("personal identity entity could not be linked")
    record = records[0]
    counts = []
    for key in ("other_users", "other_persons"):
        value = _record_field(record, key)
        if type(value) is not int or not 0 <= value <= 10**9:
            raise LookupError("personal identity entity could not be linked")
        counts.append(value)
    uuid = _plain(_record_field(record, "uuid"))
    if (
        uuid is None
        or not uuid
        or uuid != uuid.strip()
        or len(uuid) > _MAX_LABEL_CHARS
        or any(
            unicodedata.category(ch).startswith("C")
            or unicodedata.category(ch) in ("Zl", "Zp")
            or ch.isspace()
            for ch in uuid
        )
    ):
        raise LookupError("personal identity entity could not be linked")
    return counts[0], counts[1], uuid


async def ensure_user_identity_entity(
    user_id: str,
    person_name: str,
    *,
    group_id: Optional[str] = None,
) -> dict[str, Any]:
    """Ensure (u:User)-[:IS]->(p:Entity) inside the personal partition.

    Raises ValueError for missing/invalid labels, RuntimeError when the
    person is already another user's identity or this user already has a
    different identity (identity is not silently shared or multiplied),
    LookupError when the link query returns no record (e.g. duplicate
    same-named entities in the partition — never pick one silently),
    and propagates driver failures. Returns the link facts on success.
    An existing entity keeps its uuid; only a missing one is minted.
    """
    user_id = _clean_label(user_id, "user_id")
    person_name = _clean_label(person_name, "person_name")
    explicit_group = group_id is not None
    if group_id is None:
        from core.config import get_config

        group_id = get_config().memory.personal_group_id
    group_id = _clean_label(group_id, "group_id")

    # The default personal partition is matched by its literal group_id
    # 'personal' (Codex contract); an explicit or configured partition
    # stays a parameter. One query template either way, so the conflict
    # checks below cannot drift between the two forms.
    if not explicit_group and group_id == "personal":
        group_expr, params = "'personal'", {}
    else:
        group_expr, params = "$group_id", {"group_id": group_id}
    cypher = """
        OPTIONAL MATCH (existing:Entity {name: $person_name, group_id: __GROUP__})
        WITH count(existing) AS matches
        WHERE matches <= 1
        MERGE (u:User {user_id: $user_id})
        MERGE (p:Entity {name: $person_name, group_id: __GROUP__})
        ON CREATE SET p.created_at = datetime(), p.summary = ''
        SET p.uuid = coalesce(p.uuid, randomUUID())
        WITH u, p
        OPTIONAL MATCH (other:User)-[:IS]->(p)
        WHERE other.user_id <> $user_id
        WITH u, p, count(other) AS other_users
        OPTIONAL MATCH (u)-[:IS]->(other_person:Entity)
        WHERE other_person.name <> $person_name
           OR coalesce(other_person.group_id, '') <> __GROUP__
        WITH u, p, other_users, count(other_person) AS other_persons
        FOREACH (_ IN CASE WHEN other_users = 0 AND other_persons = 0
                           THEN [1] ELSE [] END |
            MERGE (u)-[:IS]->(p))
        RETURN other_users AS other_users,
               other_persons AS other_persons,
               p.uuid AS uuid
        """.replace("__GROUP__", group_expr)

    graphiti = await get_graphiti_client().ensure_ready()
    result = await graphiti.driver.execute_query(
        cypher,
        user_id=user_id,
        person_name=person_name,
        **params,
    )
    other_users, other_persons, entity_uuid = _validated_link_facts(result)
    if other_users or other_persons:
        raise RuntimeError(
            "identity conflict: "
            f"person already linked to {other_users} other user(s), "
            f"user already linked to {other_persons} other person(s); "
            "resolve manually, identity was not shared or multiplied"
        )
    logger.info("Identity linked in group %s", group_id)
    return {
        "linked": True,
        "user_id": user_id,
        "person_name": person_name,
        "group_id": group_id,
        "entity_uuid": entity_uuid,
    }
