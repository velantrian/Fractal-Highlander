"""api/jobs + experience/* Egyptian blank / null-notehead / format-Mn twins.

Probed 2026-12-16: Egyptian full/half blank (U+13441/U+13442, Lo) and
musical null notehead (U+1D159, So) were absent from the local blank sets,
so "velan"+blank minted a twin job owner, a blank alone attested an owner /
job id / tool / project, writer._norm hashed "shell"+blank as a parallel
context, and redaction let "pass<blank>word=<secret>" walk past unredacted.
Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler) twins in
experience names/writer were not refused at all, and elsewhere only
incidentally via the mixed-script heuristic; refuse them explicitly.
Visible lost sign U+13443, real notehead U+1D158, café and Велан stay legal.
"""
import pytest

from api import jobs
from experience import models, redaction, retrieval, writer
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
             "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("blank", BLANKS)
def test_jobs_blank_twins_refused(blank):
    assert jobs._clean_owner("velan" + blank) is False
    assert jobs._clean_owner(blank) is False
    assert not jobs._valid_id("job-1" + blank)
    assert not jobs._valid_id(blank)
    assert jobs._clean_prose(blank, 100) is None
    assert jobs._clean_prose("err" + blank + "or", 100) == "error"
    assert not jobs._has_visible_text(blank)


@pytest.mark.parametrize("mark", FORMAT_MN)
def test_jobs_format_mn_twins_refused(mark):
    assert jobs._clean_owner("velan" + mark) is False
    assert not jobs._valid_id("job-1" + mark)
    assert jobs._clean_prose("err" + mark + "or", 100) == "error"


@pytest.mark.parametrize("blank", BLANKS)
def test_experience_blank_twins_refused(blank):
    with pytest.raises(ValueError):
        models._clean_identifier("shell" + blank, "tool")
    with pytest.raises(ValueError):
        models._clean_identifier(blank, "tool")
    with pytest.raises(ValueError):
        models._clean_name("proj" + blank, "project")
    with pytest.raises(ValueError):
        models._clean_name(blank, "project")
    with pytest.raises(ValueError):
        models._clean_prose(blank, "goal")
    with pytest.raises(ValueError):
        writer._refuse_invisible("proj" + blank, "project", identifier=True)
    with pytest.raises(ValueError):
        writer._refuse_invisible(blank, "project", identifier=True)
    assert retrieval._clean_tool_name("shell" + blank) is None
    assert retrieval._clean_tool_name(blank) is None
    # Twin hashes as the honest spelling, never a parallel context.
    assert writer._norm("shell" + blank) == writer._norm("shell")


@pytest.mark.parametrize("mark", FORMAT_MN)
def test_experience_format_mn_twins_refused(mark):
    with pytest.raises(ValueError):
        models._clean_name("proj" + mark, "project")
    with pytest.raises(ValueError):
        writer._refuse_invisible("proj" + mark, "project", identifier=True)
    assert retrieval._clean_tool_name("shell" + mark) is None
    assert writer._norm("shell" + mark) == writer._norm("shell")


@pytest.mark.parametrize("blank", BLANKS)
def test_redaction_blank_split_secret_key_redacted(blank):
    out = redaction.redact_text("pass" + blank + "word=hunter2secret")
    assert "hunter2secret" not in out


def test_visible_neighbours_stay_legal():
    assert jobs._clean_owner("velan") == "velan"
    assert jobs._valid_id("job-1")
    assert models._clean_identifier("café", "tool") == "café"
    assert models._clean_name(f"Велан{LOST_SIGN}", "project") == f"Велан{LOST_SIGN}"
    assert models._clean_name("\U0001d158", "project") == "\U0001d158"
    assert retrieval._clean_tool_name("shell") == "shell"
    assert writer._norm("shell") == "shell"
    assert "hunter2secret" not in redaction.redact_text("password=hunter2secret")
    assert redaction.redact_text("token_count=5") == "token_count=5"
