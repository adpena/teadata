"""An enrollment share belongs to a particular TEA campus report column."""
from decimal import Decimal

import pytest

from teadata.manifest import ContractError
from teadata.native_campus_program_shares import _printed_cells, prepare_campus_program_shares


# The dyslexia row and totals are from the 2019–20 Graduation Prep Academy
# Travis TAPR p. 17. Other rows are synthetic layout controls.
_HEAD = """Texas Education Agency
2019-20 Campus Student Information
Campus Number: 227901025
---- Membership ---- ---- Enrollment ----
Campus Campus
Student Information Count Percent District State Count Percent District State
"""
_REPORT = _HEAD + """Total Students 63 100.0% 80,718 5,479,173 66 100.0% 80,911 5,493,940
Students w/ Dyslexia 5 7.9% 8.9% 4.1% 5 7.6% 8.9% 4.1%
Economically Disadvantaged 31 49.2% 3% 4% 33 50.0% 3% 4%
At-Risk 1 1.6% 3% 4% 2 3.0% 3% 4%
Foster Care 0 0.0% 3% 4% 0 0.0% 3% 4%
Homeless 0 0.0% 3% 4% 0 0.0% 3% 4%
Section 504 Students 1 1.6% 3% 4% 1 1.5% 3% 4%
Military Connected 0 0.0% 3% 4% 0 0.0% 3% 4%
Title I 2 3.2% 3% 4% 2 3.0% 3% 4%
\f""" + _HEAD + "Gifted & Talented Education 1 1.6% 3% 4% 2 3.0% 3% 4%"


def test_selects_enrollment_on_each_page():
    cells = _printed_cells(_REPORT, 2020, "227901025")
    assert len(cells) == 19
    assert (cells["CPNTALLC"], cells["CPNTDSLC"], cells["CPNTDSLP"]) == (66, 5, Decimal("7.6"))
    assert (cells["CPNT504P"], cells["CPNTFOSP"], cells["CPNTGIFC"]) == (Decimal("1.5"), 0, 2)


@pytest.mark.parametrize("old,new", [
    ("227901025", "227901026"), ("2019-20", "2020-21"), ("Membership", "Enrollment"),
    ("7.6%", "*"), ("5 7.6%", "-1 7.6%"), ("Section 504 Students", "Other"),
    ("Title I", "Foster Care"), ("Gifted & Talented Education", "Special Education"),
])
def test_report_must_be_complete_and_unambiguous(old, new):
    with pytest.raises(ContractError):
        _printed_cells(_REPORT.replace(old, new, 1), 2020, "227901025")


def test_intake_never_replaces_a_candidate_or_leaves_partial_output(tmp_path):
    occupied = tmp_path / "retained"
    occupied.mkdir()
    with pytest.raises(FileExistsError):
        prepare_campus_program_shares(sources=[], output=occupied)
    with pytest.raises(ContractError, match="receipt"):
        prepare_campus_program_shares(sources=[], output=tmp_path / "empty")
    assert list(tmp_path.iterdir()) == [occupied]
