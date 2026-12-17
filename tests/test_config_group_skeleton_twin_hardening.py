"""Config group-id visual-twin scope collisions.

Probed 2026-12-16: the four memory group ids were collision-checked
by casefold alone, so personal="l1" beside project="I1", "O0"/"00",
all-Cyrillic "асе" beside Latin "ace", "log1"/"logl" and
"data_o"/"data_0" partitioned memory into scopes nobody can tell
apart in logs or UI -- the exact leak the collision check exists to
prevent, wearing a visual twin. Same skeleton registries as
Observer/access_gate (cross-script homoglyphs, upper folded before
casefold, same-script l/I/1 and O/0); S/5, Z/2, B/8, rn/m, cl/d stay
distinct, stored ids verbatim, a single twin-shaped id stays valid.
"""
import pytest

from core.config import MemorySettings

TWIN_PAIRS = (
    ("l1", "I1"),
    ("O0", "00"),
    ("ace", "асе"),          # all-Cyrillic twin
    ("e1", "е1"),            # Cyrillic е
    ("Ox", "Ох"),            # Cyrillic О + х
    ("log1", "logl"),
    ("data_o", "data_0"),
    ("personal", "PERSONAL"),  # case control
)


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_visual_twin_group_ids_refused(a, b):
    with pytest.raises(ValueError, match="must differ"):
        MemorySettings(personal_group_id=a, project_group_id=b,
                       knowledge_group_id="know-x",
                       experience_group_id="exp-y")


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_visual_twin_refused_in_any_slot_pair(a, b):
    with pytest.raises(ValueError, match="must differ"):
        MemorySettings(personal_group_id="pers-x", project_group_id="proj-y",
                       knowledge_group_id=a, experience_group_id=b)


def test_singleton_twin_shaped_and_distinct_ids_stay_legal():
    assert MemorySettings(personal_group_id="l1").personal_group_id == "l1"
    s = MemorySettings(personal_group_id="s5", project_group_id="55",
                       knowledge_group_id="z2", experience_group_id="22")
    assert s.personal_group_id == "s5" and s.project_group_id == "55"
    d = MemorySettings()
    assert (d.personal_group_id, d.project_group_id,
            d.knowledge_group_id, d.experience_group_id) == (
                "personal", "project", "knowledge", "experience")
