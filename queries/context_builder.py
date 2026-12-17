from typing import Optional, Dict, Any, Tuple
from datetime import date, datetime, timedelta, timezone
import itertools
import re
import unicodedata
import logging

# Import filters for robust temporal retrieval
from graphiti_core.search.search_filters import SearchFilters, DateFilter, ComparisonOperator
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
from core.access_gate import _SKELETON, _SKELETON_UPPER, _identity_key
from core.driver_bounds import bounded_await
from core.erasure_guard import visible_node

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, HOLES=30/30) escaped
    # verbatim with its message -- replacing every fail-closed None
    # of build_agent_context (bad/too-long entity, unavailable group
    # ids, search failure, missing driver, bulk-fetch failure); a
    # logger-raised CancelledError also impersonated genuine outer
    # cancellation. Same guard as core.safe_graphiti/core.memory_ops.
    # The logger call itself is sync with no await point, so no
    # genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass

def _real_isinstance(value: Any, types) -> bool:
    # isinstance() consults a hostile __class__ property, which can
    # raise KeyboardInterrupt/SystemExit(secret) verbatim or spoof a
    # base class it does not have (2026-12-17 probe, HOLES=24/39).
    # type() never consults __class__; honest subclasses still pass.
    return issubclass(type(value), types)


DEFAULT_CONTEXT_GROUP_IDS = ("personal", "project", "knowledge", "experience")

# Hard bounds: memory content is untrusted data. One node must not be able to
# blow up the agent context or forge extra fact lines with embedded newlines.
_MAX_ENTITY_CHARS = 500
_MAX_NODE_TEXT_CHARS = 240
_MAX_REL_CHARS = 80
_MAX_CONTEXT_CHARS = 12_000
_MAX_EDGES_SCANNED = 500
_MAX_RECORDS_SCANNED = 1_000
# Only a bounded head is ever cleaned: a 20M-char stored summary must not
# cost seconds of per-character category checks to yield 240 chars.
_MAX_TEXT_SCAN_CHARS = 65_536
_MAX_ENTITY_INPUT_CHARS = 10_000
# Clock skew allowance for valid_at; a fact valid next year is not current.
_VALID_AT_SKEW = timedelta(days=1)
# Fast context path must degrade honestly, never hang on a stuck driver:
# a hung search/fetch returns None (no context) within this budget.
_SEARCH_TIMEOUT_SECONDS = 10.0
_FETCH_TIMEOUT_SECONDS = 10.0

_REL_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ -]*")

# Case-preserving same-script folds for rendered-fact dedupe (mirror of
# queries/dedupe_entities._group_key): l/I/i read as 1, O/o as 0, while
# honest case still separates ("Polish"/"polish" are different facts).
_FACT_SAME_SCRIPT = str.maketrans({"l": "1", "I": "1", "i": "1",
                                   "O": "0", "o": "0"})


# Reserved placeholder text, compared by visual-twin identity key:
# exact lower() let "unkn0wn" and Cyrillic/Greek-o twins render as a
# real fact instead of the unknown placeholder (2026-12-16 probe).
_UNKNOWN_KEY = _identity_key("unknown")


def _fact_key(fact: str) -> str:
    """Visual identity of a rendered fact line, case preserved.

    Exact-string dedupe printed "Hub RELATES_TO Ada" beside its
    Cyrillic-А twin as two facts (2026-12-16 probe); the skeleton
    folds homoglyph/same-script twins onto the first spelling.
    """
    return fact.translate(_SKELETON_UPPER) \
        .translate(_SKELETON).translate(_FACT_SAME_SCRIPT)

# Blank-rendering glyphs that are neither Cf nor Zs: braille blank,
# Hangul fillers, object replacement, halfwidth filler, combining
# grapheme joiner, Khmer inherent vowels. They render as nothing (or
# plain space) yet survive strip()/split(), so "Ada\u2800" would mint a
# visually identical twin of "Ada" and a lone glyph would attest as a
# real fact line. Private-use (Co) and unassigned (Cn) code points are
# the same trick in other planes.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


# Mc viramas render as nothing after a base letter: "Ada" + U+A9C0 printed
# as a second fact/entity beside honest "Ada", and as an id it minted a
# twin node. Dropped from rendered text, refused in ids; visible Mc
# vowel signs stay legitimate.
from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_variation_selector(ch: str) -> bool:
    return "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"


def _one_line(val: Any, cap: int) -> Optional[str]:
    """Collapse any value to a single bounded line, or None when empty.

    Newlines/control characters become spaces so stored memory text cannot
    forge additional ``- fact`` lines in the rendered context.
    """
    if not _real_isinstance(val, str):
        # Never coerce: a dict/list/number summary is corrupt data, and
        # str() of it would render invented structure as a memory fact.
        return None
    if type(val) is not str:
        # A hostile str subclass can lie about len/iteration; take a
        # bounded head of the *stored* characters via the base class
        # first (encoding a 100M-char shell whole would defeat the cap),
        # then rebuild a plain str through the unbound encoder.
        try:
            head = str.__getitem__(val, slice(0, _MAX_TEXT_SCAN_CHARS))
            val = str.encode(head, "utf-8", "surrogatepass").decode(
                "utf-8", "surrogatepass"
            )
        except Exception:
            return None
    # Drop format/control/surrogate characters (bidi overrides, zero-width)
    # so stored text cannot visually spoof the rendered fact or header.
    # Bounded head only: text hiding behind >64k of whitespace/invisibles
    # is corrupt data, honestly dropped instead of scanned whole.
    # Early stop: once far more non-space text is kept than the cap can
    # render, scanning the rest of a 64k summary only to truncate it to
    # 240 chars is wasted work on the fast path (a hub node re-cleaned
    # per edge cost ~525 ms/build, 2026-12-16 probe). The margin keeps
    # NFC composition at the cut local to the discarded tail; if the
    # kept prefix still collapses to near the cap (combining-mark
    # floods), fall back to the full bounded scan below.
    kept = []
    non_space = 0
    early = False
    for ch in val[:_MAX_TEXT_SCAN_CHARS]:
        if (
            ch in _BLANK_GLYPHS
            or ch in _FORMAT_MN
            or ch in _MC_VIRAMAS
            or (
                unicodedata.category(ch) in {"Cf", "Cc", "Cs", "Zl", "Zp", "Co", "Cn"}
                and ch not in "\t\n\r"
            )
        ):
            continue
        kept.append(ch)
        if not ch.isspace():
            non_space += 1
            if non_space > cap + 64:
                early = True
                break
    cleaned = "".join(kept)
    if early:
        probe = " ".join(unicodedata.normalize("NFC", cleaned).split())
        if len(probe) <= cap + 32:
            # Exotic prefix: composition ate the margin, so the cut is
            # not provably local. Rescan the whole bounded head.
            cleaned = "".join(
                ch
                for ch in val[:_MAX_TEXT_SCAN_CHARS]
                if ch not in _BLANK_GLYPHS
                and ch not in _FORMAT_MN
                and ch not in _MC_VIRAMAS
                and (
                    unicodedata.category(ch)
                    not in {"Cf", "Cc", "Cs", "Zl", "Zp", "Co", "Cn"}
                    or ch in "\t\n\r"
                )
            )
    # NFC fold: an NFD spelling renders identically to the NFC one, so
    # without folding the same fact would print twice as two "facts".
    s = " ".join(unicodedata.normalize("NFC", cleaned).split())
    if not s or _identity_key(s) == _UNKNOWN_KEY:
        return None
    # A visible base is required: combining marks / variation selectors
    # alone render as nothing yet would attest as a real entity/fact.
    # This is free text, not an identity: punctuation prose ("...") and
    # emoji stay legal here; phantom refusal lives in _clean_id.
    if not any(
        unicodedata.category(ch)[0] in "LNPS" and not _is_variation_selector(ch)
        for ch in s
    ):
        return None
    if len(s) > cap:
        s = s[:cap].rstrip() + "..."
    return s


def _is_deleted(val: Any) -> bool:
    """Fail closed: only a clearly-false flag means visible.

    ``deleted=1``, ``deleted="evt"`` or any other corrupt truthy value is
    not proof of visibility; erased memory must not render on a guess.
    """
    if val is None or val is False:
        return False
    if type(val) is bool:
        return True
    if type(val) in (int, float):
        return val != 0
    if type(val) is str:
        return val.strip().lower() not in {"", "false", "0", "no"}
    # Subclasses can lie in strip()/__eq__/__len__ ("true" reporting
    # itself "false"); a non-exact flag is corrupt, so fail closed.
    return True


def _quarantine_blocks(val: Any) -> bool:
    """Any non-empty quarantine marker blocks, whatever its shape."""
    if val is None or val is False:
        return False
    if type(val) in (list, tuple, set, frozenset, dict, str, bytes):
        return len(val) > 0
    if type(val) in (int, float):
        return val != 0
    # A list subclass lying in __len__ must not hide a quarantine marker.
    return True


def _context_group_ids() -> Optional[Tuple[str, ...]]:
    """Canonical namespaces from config, not hardcoded literals.

    A deployment that renames its groups must search its own namespaces;
    searching the literal defaults would read foreign/empty memory.
    Invalid config fails closed (None) instead of guessing defaults.
    """
    try:
        from core.config import get_config

        memory = get_config().memory
        ids = (
            memory.personal_group_id,
            memory.project_group_id,
            memory.knowledge_group_id,
            memory.experience_group_id,
        )
    except Exception:
        return None
    cleaned = tuple(_clean_id(group_id) for group_id in ids)
    if any(group_id is None for group_id in cleaned):
        return None
    if len(set(cleaned)) != len(cleaned):
        return None
    return cleaned  # type: ignore[return-value]


def _valid_at_is_current(val: Any) -> bool:
    """A future-dated or unparseable valid_at is not a current fact."""
    if val is None:
        return True
    native = getattr(val, "to_native", None)
    if callable(native):
        try:
            val = native()
        except Exception:
            return False
    if type(val) is str:
        text = val.strip()
        if not text or len(text) > 64:
            return False
        # Central contract, not bare fromisoformat: twin spellings
        # (arbitrary separator, "+00:60" carried an hour, overprecise
        # fraction, week without weekday, "-00:00" unknown offset)
        # attested a current fact here while normalize_dt refused the
        # same stored string (2026-12-17 probe). Naive/bare-date still
        # mean UTC, as before.
        from core.datetime_utils import normalize_dt

        val = normalize_dt(text)
        if val is None:
            return False
    if type(val) is datetime:
        moment = val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    elif type(val) is date:
        moment = datetime(val.year, val.month, val.day, tzinfo=timezone.utc)
    else:
        # str/datetime subclasses can lie in strip()/tzinfo; not current.
        return False
    try:
        return moment <= datetime.now(timezone.utc) + _VALID_AT_SKEW
    except Exception:
        return False


def _clean_id(val: Any) -> Optional[str]:
    """Exact identifier only: padded/look-alike uuids are a different id."""
    if type(val) is not str or not val or len(val) > 256:
        return None
    # NFKC too: fullwidth/math-bold/circled/ligature/superscript twins
    # render as the plain uuid/group_id yet are a parallel identity.
    if val != val.strip() or val != unicodedata.normalize("NFKC", val):
        return None
    if any(
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or _is_variation_selector(ch)
        or unicodedata.category(ch) in {"Cf", "Cc", "Cs", "Zl", "Zp", "Zs", "Co", "Cn"}
        for ch in val
    ):
        return None
    # Combining-only ids render as nothing; an identifier needs a
    # visible letter/number/other-symbol base (emoji/Cyrillic kept,
    # currency-only "$" refused).
    if not any(
        unicodedata.category(ch)[0] in "LN"
        or unicodedata.category(ch) == "So"
        for ch in val
    ):
        return None
    return val


_UNREADABLE = object()


def _has_attr_slot(obj: Any, name: str) -> bool:
    """True if `name` exists without invoking its getter."""
    try:
        if name in vars(obj):
            return True
    except BaseException:  # noqa: BLE001 - hostile __dict__, sync
        pass
    for klass in type(obj).__mro__:
        if name in vars(klass):
            return True
    return False


def _edge_field(edge: Any, name: str) -> Any:
    """Field value, or _UNREADABLE when missing/raising.

    Missing is not None: an edge that does not carry its currency /
    deletion fields at all cannot prove it is current and visible
    (same fail-closed rule as search_strategies._currency_attr).
    Extra stored properties may live in the ``attributes`` dict.
    """
    try:
        value = getattr(edge, name)
        present = True
    except BaseException:  # noqa: BLE001 - sync read, fail closed
        if _has_attr_slot(edge, name):
            return _UNREADABLE
        value, present = None, False
    try:
        attributes = getattr(edge, "attributes")
    except BaseException:  # noqa: BLE001 - sync read, fail closed
        if _has_attr_slot(edge, "attributes"):
            return _UNREADABLE
        return value if present else _UNREADABLE
    if _real_isinstance(attributes, dict) and dict.__contains__(attributes, name):
        stored = dict.get(attributes, name)
        if not present:
            return stored
        # Direct attribute and stored property disagree (deleted=None
        # over attributes.deleted=True): unreadable, hence not current.
        try:
            agree = value is stored or (type(value) is type(stored)
                                        and value == stored)
        except BaseException:  # noqa: BLE001 - hostile __eq__, sync
            agree = False
        return value if agree else _UNREADABLE
    return value if present else _UNREADABLE


def _edge_is_current(edge: Any, group_ids: Tuple[str, ...]) -> bool:
    """A search hit is not proof the relation is current/trusted.

    The search filter already asks for invalid_at IS NULL inside the
    canonical groups; a stale/corrupt result object must not resurrect
    an expired, deleted, quarantined or foreign-namespace relation.
    A missing group_id is not canonical either: scoped search results
    always carry one, so its absence means corrupt/foreign data.
    Missing currency/deletion fields are unreadable, not "current":
    only a present None/False proves the edge was never invalidated,
    deleted or quarantined.
    """
    group_id = _edge_field(edge, "group_id")
    # Exact plain str only: an EqStr subclass whose __eq__ always answers
    # True would otherwise attest a foreign namespace as canonical.
    if type(group_id) is not str or group_id not in group_ids:
        return False
    deleted = _edge_field(edge, "deleted")
    if deleted is _UNREADABLE or _is_deleted(deleted):
        return False
    quarantined = _edge_field(edge, "erasure_quarantined")
    if quarantined is _UNREADABLE or _is_deleted(quarantined):
        return False
    quarantine = _edge_field(edge, "erasure_quarantine")
    if quarantine is _UNREADABLE or _quarantine_blocks(quarantine):
        return False
    for attr in ("invalid_at", "expired_at"):
        value = _edge_field(edge, attr)
        if value is _UNREADABLE or value is not None:
            return False
    valid_at = _edge_field(edge, "valid_at")
    if valid_at is _UNREADABLE:
        return False
    return _valid_at_is_current(valid_at)


def _record_get(record: Any, key: str) -> Any:
    """Read one field without trusting a subclass's __getitem__/get.

    Dict records are read through the base class (a dict subclass can
    forge group_id/deleted while storing foreign/deleted values); a real
    driver Record keeps its own get(), and every value is exact-type
    validated by the caller before it can attest anything.
    """
    if _real_isinstance(record, dict):
        return dict.get(record, key)
    try:
        getter = getattr(record, "get", None)
        if callable(getter):
            return getter(key)
        return record[key]
    except BaseException:  # noqa: BLE001 - sync read, fail closed
        return None


def _record_field_or_unreadable(record: Any, key: str) -> Any:
    """Record field, or _UNREADABLE when the key is absent/raising.

    The fetch query always returns deleted/erasure_* keys (None when
    the property is absent in the graph); a row without the key at
    all is malformed and must not render as a visible node.
    """
    if _real_isinstance(record, dict):
        if not dict.__contains__(record, key):
            return _UNREADABLE
        return dict.get(record, key)
    try:
        return record[key]
    except BaseException:  # noqa: BLE001 - sync read, fail closed
        return _UNREADABLE


def _bounded_iterable(val: Any) -> bool:
    """Exact list/tuple, or a plain iterator (generator) as established.

    Container *subclasses* are refused: their __iter__/__len__ can invent
    edges/records that were never stored. Generators stay trusted as
    iterators and are capped by islice before materialising.
    """
    if type(val) in (list, tuple):
        return True
    if _real_isinstance(val, (list, tuple, set, frozenset, dict, str, bytes)):
        return False
    try:
        return hasattr(val, "__next__") and hasattr(val, "__iter__")
    except BaseException:  # noqa: BLE001 - hostile __getattr__, sync
        return False


async def build_agent_context(graphiti, entity_name: str, context_size: str = "full") -> Optional[str]:
    """
    Build context window for LLM agent using optimized bulk fetching.

    Retrieval is intentionally bounded to the canonical trusted namespaces.
    Imported/untrusted namespaces are not searched by this operator path.

    context_size: "minimal" (5 nodes) | "medium" (15 nodes) | "full" (50 nodes)
    Invalid entity/context_size values fail closed to None / the medium size
    instead of crashing or searching for a coerced garbage query.
    """

    if not _real_isinstance(entity_name, str):
        _safe_log("error", "build_agent_context: entity_name must be a non-empty string")
        return None
    # Stored length via the base class: a subclass lying in __len__/strip
    # must not smuggle an unbounded query past the input cap.
    if str.__len__(entity_name) > _MAX_ENTITY_INPUT_CHARS:
        _safe_log("error", "build_agent_context: entity_name too long")
        return None
    entity = _one_line(entity_name, _MAX_ENTITY_CHARS)
    if not entity:
        return None

    group_ids = _context_group_ids()
    if group_ids is None:
        _safe_log("error", "build_agent_context: canonical group ids unavailable")
        return None

    size_map = {
        "minimal": 5,
        "medium": 15,
        "full": 50,
    }
    size_key = context_size.strip().lower() if type(context_size) is str else ""
    limit = size_map.get(size_key, 15)

    try:
        search_filter = SearchFilters(
            invalid_at=[[DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)]]
        )
        # bounded_await, not wait_for (2026-12-16 probe): a search
        # swallowing CancelledError attested forged edges at the budget
        # and late edges at 7x it as trusted context; a self-cancel
        # escaped as outer cancellation. Abandoned reply is discarded;
        # expiry/self-cancel degrade to honest no-context below.
        search_result = await bounded_await(
            graphiti.search_(
                query=entity,
                config=COMBINED_HYBRID_SEARCH_RRF,
                search_filter=search_filter,
                group_ids=list(group_ids),
            ),
            _SEARCH_TIMEOUT_SECONDS,
        )
        raw_edges = getattr(search_result, "edges", None) if search_result else None
        # Exact container only: a list subclass can invent edges in
        # __iter__ that were never in storage.
        if not _bounded_iterable(raw_edges):
            return None
        edges = list(itertools.islice(iter(raw_edges), _MAX_EDGES_SCANNED))
    except Exception as e:
        _safe_log("error", "Error searching graphiti for context: %s", safe_type_name(e))
        return None

    if not edges:
        return None

    # Filter BEFORE the limit: foreign/expired/duplicate hits at the top
    # of the ranking must not starve valid facts out of a small context.
    # Only non-empty string UUIDs are usable; anything else from a corrupt
    # search result drops that edge instead of crashing the whole build.
    uuids = set()
    valid_edges = []
    seen_edge_keys = set()
    # Twin uuids are one identity named twice: ep1->epl rendered as a
    # self-fact, and epO="Ada" beside ep0="Eve" both spoke conflicting
    # facts for the same node (2026-12-16 probe). A twin pair is an
    # identity conflict, never folded: neither spelling may speak,
    # mirroring the duplicate-row conflict below.
    uuid_by_identity: Dict[str, str] = {}
    twin_conflicted = set()
    for edge in edges:
        # No limit cap here: edges whose endpoint nodes turn out dead,
        # missing or conflicted must not eat the context budget and
        # starve a later valid fact. The scan itself is bounded
        # (_MAX_EDGES_SCANNED); the limit applies to rendered facts.
        src_uuid = _clean_id(getattr(edge, "source_node_uuid", None))
        tgt_uuid = _clean_id(getattr(edge, "target_node_uuid", None))
        if not (src_uuid and tgt_uuid):
            continue
        if _identity_key(src_uuid) == _identity_key(tgt_uuid):
            continue
        for endpoint in (src_uuid, tgt_uuid):
            identity = _identity_key(endpoint)
            first = uuid_by_identity.setdefault(identity, endpoint)
            if first != endpoint:
                twin_conflicted.add(first)
                twin_conflicted.add(endpoint)
        if not _edge_is_current(edge, group_ids):
            continue
        rel_raw = getattr(edge, "relationship_type", "RELATES_TO")
        rel = _one_line(rel_raw, _MAX_REL_CHARS) if _real_isinstance(rel_raw, str) else None
        if not rel or not _REL_RE.fullmatch(rel):
            rel = "RELATES_TO"
        edge_key = (src_uuid, tgt_uuid, rel)
        if edge_key in seen_edge_keys:
            continue
        seen_edge_keys.add(edge_key)
        uuids.add(src_uuid)
        uuids.add(tgt_uuid)
        # Snapshot plain values now: re-reading attributes at render time
        # would let a flipping property swap in a different node pair
        # than the one that passed the trust checks (TOCTOU).
        valid_edges.append((src_uuid, tgt_uuid, rel))

    # Conflicted twin spellings are not even fetched: their edges find
    # no node at render time and drop, while honest facts still speak.
    uuids -= twin_conflicted
    if not uuids:
        return None

    driver = getattr(graphiti, "driver", None) or getattr(graphiti, "_driver", None)
    if not driver:
        _safe_log("error", "Graphiti driver not found")
        return None

    node_map: Dict[str, Dict[str, Any]] = {}

    fetch_query = """
    MATCH (n)
    WHERE n.uuid IN $uuids
      AND n.group_id IN $group_ids
      AND """ + visible_node("n") + """
    RETURN n.uuid as uuid,
           labels(n) as labels,
           n.name as name,
           n.summary as summary,
           n.content as content,
           n.episode_body as episode_body,
           n.deleted as deleted,
           n.erasure_quarantined as erasure_quarantined,
           n.erasure_quarantine as erasure_quarantine,
           n.group_id as group_id
    """

    try:
        if hasattr(driver, "execute_query"):
            res = await bounded_await(
                driver.execute_query(
                    fetch_query, uuids=sorted(uuids), group_ids=list(group_ids)
                ),
                _FETCH_TIMEOUT_SECONDS,
            )
            records = res.records
        else:
            async def _fetch_via_session():
                async with driver.session() as session:
                    res = await session.run(
                        fetch_query,
                        uuids=sorted(uuids),
                        group_ids=list(group_ids),
                    )
                    return await res.list()

            records = await bounded_await(
                _fetch_via_session(), _FETCH_TIMEOUT_SECONDS
            )

        if not _bounded_iterable(records):
            return None
        conflicted = set()
        for record in itertools.islice(iter(records), _MAX_RECORDS_SCANNED):
            try:
                uuid = _clean_id(_record_get(record, "uuid"))
                if not uuid or uuid not in uuids:
                    continue
                # Scope first: a foreign-namespace duplicate row must
                # not displace or conflict-kill the canonical node;
                # row order must not decide which copy speaks. The
                # query filters by group; re-check in Python so a
                # foreign row can never enter via a stale driver. A
                # missing group is not canonical either.
                try:
                    group_id = _record_get(record, "group_id")
                except Exception:
                    group_id = None
                if type(group_id) is not str or group_id not in group_ids:
                    continue
                # Visibility fields must be present keys (None = the
                # property is absent in the graph, which visible_node
                # already coalesced); a row without them is unreadable,
                # not a visible node.
                visibility = {
                    key: _record_field_or_unreadable(record, key)
                    for key in ("deleted", "erasure_quarantined",
                                "erasure_quarantine")
                }
                if any(value is _UNREADABLE for value in visibility.values()):
                    continue
                if uuid in node_map or uuid in conflicted:
                    # Duplicate canonical rows for one uuid are an
                    # identity conflict: neither copy may speak.
                    conflicted.add(uuid)
                    node_map.pop(uuid, None)
                    continue
                labels = _record_get(record, "labels")
                if type(labels) not in (list, tuple):
                    labels = []

                def _field(key: str) -> Any:
                    try:
                        return _record_get(record, key)
                    except Exception:
                        return None

                node_map[uuid] = {
                    "uuid": uuid,
                    # Only canonical labels: an invisible-twin or
                    # invisible-only label must not shadow the real
                    # first label ("Episodic") or attest as a type.
                    "labels": [
                        label
                        for label in itertools.islice(iter(labels), 32)
                        if type(label) is str and _one_line(label, 256) == label
                    ],
                    "name": _field("name"),
                    "summary": _field("summary"),
                    "content": _field("content"),
                    "episode_body": _field("episode_body"),
                    "deleted": visibility["deleted"],
                    "erasure_quarantined": visibility["erasure_quarantined"],
                    "erasure_quarantine": visibility["erasure_quarantine"],
                }
            except Exception:
                # One corrupt record must not sink the whole context.
                continue
    except Exception as e:
        _safe_log("error", "Error bulk fetching nodes: %s", safe_type_name(e))
        return None

    def is_hashy(val: str) -> bool:
        return bool(val and re.fullmatch(r"[0-9a-fA-F-]{8,}", val))

    def get_node_text(node_data: Dict[str, Any]) -> str:
        if not node_data:
            return "unknown"
        labels = node_data.get("labels") or []
        label = labels[0] if labels else ""
        if label == "Episodic":
            for attr in ("summary", "content", "episode_body"):
                val = _one_line(node_data.get(attr), _MAX_NODE_TEXT_CHARS)
                if val:
                    return val
        # source_description is provenance, not identity: rendering it as
        # the node would present "imported from X" as who/what it is.
        for attr in ("summary", "name"):
            val = _one_line(node_data.get(attr), _MAX_NODE_TEXT_CHARS)
            if not val:
                continue
            if attr == "name" and is_hashy(val):
                continue
            return val
        return node_data.get("uuid", "unknown")

    # Cache rendered node text per uuid: a hub node on 50 edges was
    # re-cleaned 50 times (the 525 ms/build above). Node rows are
    # already snapshotted plain dicts, so the cache cannot go stale
    # within one build.
    node_text_cache: Dict[str, str] = {}

    def cached_node_text(uuid: str, node_data: Dict[str, Any]) -> str:
        text = node_text_cache.get(uuid)
        if text is None:
            text = get_node_text(node_data)
            node_text_cache[uuid] = text
        return text

    facts = []
    seen_facts = set()
    for src_uuid, tgt_uuid, rel in valid_edges:
        if len(facts) >= limit:
            break

        src_node = node_map.get(src_uuid)
        tgt_node = node_map.get(tgt_uuid)
        if not src_node or not tgt_node:
            continue
        if _is_deleted(src_node.get("deleted")) or _is_deleted(tgt_node.get("deleted")):
            continue
        if _is_deleted(src_node.get("erasure_quarantined")) or _is_deleted(
            tgt_node.get("erasure_quarantined")
        ):
            continue
        if _quarantine_blocks(src_node.get("erasure_quarantine")) or _quarantine_blocks(
            tgt_node.get("erasure_quarantine")
        ):
            continue

        src_txt = cached_node_text(src_uuid, src_node)
        tgt_txt = cached_node_text(tgt_uuid, tgt_node)
        if is_hashy(src_txt) and is_hashy(tgt_txt):
            continue

        fact_str = f"- {src_txt} {rel} {tgt_txt}"
        fact_key = _fact_key(fact_str)
        if fact_key not in seen_facts:
            facts.append(fact_str)
            seen_facts.add(fact_key)

    if not facts:
        return None

    context = f"You have the following context about '{entity}':\n\n"
    context += "\n".join(facts)
    if len(context) > _MAX_CONTEXT_CHARS:
        context = context[:_MAX_CONTEXT_CHARS].rstrip() + "\n..."
    return context
