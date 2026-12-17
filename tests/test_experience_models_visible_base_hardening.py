import pytest
from pydantic import ValidationError
from experience.models import (
    ErrorEvent, ExperienceIngestRequest, TestRunEvent, ToolCallEvent,
    ToolCallProvenance,
)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
           "\U0001134d", "\U000116b6", "\U0001193d"]

@pytest.mark.parametrize("v", VIRAMAS)
def test_mc_virama_identifier_twins_refused(v):
    for make in (
        lambda: ExperienceIngestRequest(run_id="owner" + v),
        lambda: ExperienceIngestRequest(branch="main" + v),
        lambda: ToolCallEvent(tool="shell" + v),
        lambda: ToolCallProvenance(capabilities=["read" + v]),
        lambda: ExperienceIngestRequest(project="proj" + v),
    ):
        with pytest.raises(ValidationError):
            make()

@pytest.mark.parametrize("bad", ["...", "///", "\u0301\u0301", "---", "\u2800"])
def test_phantom_names_and_prose_refused(bad):
    for make in (
        lambda: ExperienceIngestRequest(project=bad),
        lambda: ExperienceIngestRequest(repo=bad),
        lambda: ExperienceIngestRequest(affected_files=[bad]),
        lambda: ExperienceIngestRequest(goal=bad),
        lambda: ToolCallEvent(tool="x", command=bad),
        lambda: TestRunEvent(command=bad),
        lambda: TestRunEvent(command="pytest", summary=bad),
        lambda: ErrorEvent(error_type="E", file=bad),
        lambda: ErrorEvent(error_type="E", message=bad),
    ):
        with pytest.raises(ValidationError):
            make()

def test_me_and_vs_twins_refused_emoji_kept():
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(project="abc\u20dd")
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(project="abc\ufe0f")
    assert ExperienceIngestRequest(project="☀️").project == "☀️"

def test_honest_content_kept():
    req = ExperienceIngestRequest(
        project="किताब", goal="Велан café ☀️ $100",
        affected_files=["", "  ", "a.py", "a.py"],
    )
    assert req.project == "किताब"
    assert req.affected_files == ["", "  ", "a.py", "a.py"]
    # Raw stdout is verbatim output, not attested prose.
    assert ToolCallEvent(tool="x", stdout="...").stdout == "..."
    assert ExperienceIngestRequest(goal="  ").goal == "  "
