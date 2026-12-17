"""Container parity for raw item caps / bytes refusal (2026-12-17).

List/tuple items were raw-capped (4096) and bytes refused before
pydantic could decode them, but set/frozenset and generator items
skipped that gate: a 200K padding shell and a bytes spelling attested
through those containers while the identical list spelling was
refused. The gate must not depend on the container type.
"""

import pytest
from pydantic import ValidationError

from core.custom_entities import ProjectEntity, TeamEntity

SHELL = " " * 200000 + "core"


def _containers(item):
    return [
        [item],
        (item,),
        {item},
        frozenset({item}),
        (x for x in [item]),
        iter([item]),
    ]


@pytest.mark.parametrize("idx", range(6))
def test_oversized_shell_refused_in_every_container(idx):
    with pytest.raises(ValidationError):
        ProjectEntity(name="ok", components=_containers(SHELL)[idx])


@pytest.mark.parametrize("idx", range(6))
def test_bytes_refused_in_every_container(idx):
    with pytest.raises(ValidationError):
        ProjectEntity(name="ok", components=_containers(b"core")[idx])


@pytest.mark.parametrize("idx", range(6))
def test_bytes_invisible_twin_refused_in_every_container(idx):
    with pytest.raises(ValidationError):
        ProjectEntity(
            name="ok",
            components=_containers("own\u200ber".encode())[idx],
        )


def test_honest_items_still_accepted_in_every_container():
    for idx in range(6):
        project = ProjectEntity(name="ok", components=_containers("core")[idx])
        assert list(project.components) == ["core"]
    team = TeamEntity(team_name="t", members={"velan"}, focus="work")
    assert list(team.members) == ["velan"]


def test_small_padding_still_accepted():
    project = ProjectEntity(name="ok", components={"  core  "})
    assert list(project.components) == ["core"]
