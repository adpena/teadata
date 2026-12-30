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


# 2019–20 Graduation Prep Academy Travis. District/state columns are synthetic.
_EXTRA = """
African American 5 7.9% 3% 4% 6 9.1% 3% 4%
Hispanic 55 87.3% 3% 4% 57 86.4% 3% 4%
White 3 4.8% 3% 4% 3 4.5% 3% 4%
American Indian 0 0.0% 3% 4% 0 0.0% 3% 4%
Asian 0 0.0% 3% 4% 0 0.0% 3% 4%
Pacific Islander 0 0.0% 3% 4% 0 0.0% 3% 4%
Two or More Races 0 0.0% 3% 4% 0 0.0% 3% 4%
English Learners (EL) 17 27.0% 3% 4% 17 25.8% 3% 4%
Special Education 6 9.5% 3% 4% 6 9.1% 3% 4%
"""


def test_complete_demographic_projection_checks_year_and_enrollment_columns():
    report = _REPORT + _EXTRA
    cells = _printed_cells(report, 2020, "227901025", expanded=True)
    assert len(cells) == 37
    assert _printed_cells(report, 2020, "227901025").items() < cells.items()
    assert (cells["CPNTBLAC"], cells["CPNTHISP"], cells["CPNTLEPP"], cells["CPNTSPEP"]) == (
        6, Decimal("86.4"), Decimal("25.8"), Decimal("9.1"))
    later = report.replace("English Learners (EL)", "EB Students/EL")
    assert _printed_cells(later.replace("2019-20", "2020-21"), 2021, "227901025", expanded=True) == cells
    for broken in (later, _REPORT, report + _EXTRA, report.replace("Asian ", "Other ")):
        with pytest.raises(ContractError):
            _printed_cells(broken, 2020, "227901025", expanded=True)


@pytest.mark.parametrize("expanded", [False, True])
def test_export_shape_bound_to_acquisition_even_for_same_csv(expanded):
    from types import SimpleNamespace

    from teadata import native_campus_program_shares as stud

    source = stud._source(2020)
    key = SimpleNamespace(dataset=stud.DATASET, table="student_enrollment", scope="campus", edition="2020",
                          revision_sha256=stud.EditionKey.source_revision((source.csv_sha256,)))
    parameters = {"original_publisher_receipt": source.csv_receipt}
    record = {"artifact": {"sha256": source.csv_sha256}, "parameters": parameters}
    release = SimpleNamespace(catalog=SimpleNamespace(acquisitions=lambda *a, **kw: [record]))
    if expanded:
        parameters["projection_id"] = stud._EXPANDED
    for shape in (expanded, not expanded):
        fields = stud._codes(shape)
        contract = {"key_columns": ["campus_number"],
                    "column_support": stud._student_support(["campus_number"], tuple(fields))}
        artifact = SimpleNamespace(edition=key, contract=contract, public_columns=["campus_number", *fields])
        order = "ALL BLA HIS WHI IND ASI PCI TWO ECO 504 LEP DSL FOS HOM TT1 MLC RSK GIF SPE".split()
        names = {code: field for field, code in fields.items()}
        headers = [{"field": "campus_number", "code": "CAMPUS"}]
        headers.extend({"field": names[code], "code": code} for group in order for unit in "CP"
                       if (code := f"CPNT{group}{unit}") in names)
        if shape == expanded:
            assert len(stud.export_columns(release, artifact, headers)) == (38 if expanded else 20)
            headers[-1], headers[-2] = headers[-2], headers[-1]
        with pytest.raises(ContractError, match="binding"):
            stud.export_columns(release, artifact, headers)
    parameters["projection_id"] = "unknown"
    with pytest.raises(ContractError, match="Unknown"):
        stud.export_columns(release, artifact, headers)


def test_district_state_controls_follow_enrollment_on_both_pages():
    report = (_REPORT + _EXTRA).replace("3% 4%", "3.0% 4.0%").replace(
        "9.1% 3.0% 4.0%", "9.1% 5.1% 6.2%")
    cells = _printed_cells(report, 2020, "227901025", expanded=True, benchmarks=True)
    assert len(cells) == 37 + 2 * 19
    assert (cells["DPNTALLC"], cells["SPNTALLC"]) == (80911, 5493940)
    assert (cells["DPNTSPEP"], cells["SPNTSPEP"]) == (Decimal("5.1"), Decimal("6.2"))
    assert "DPNTSPEC" not in cells
    for bad in (report.replace("80,911", "8,0911"), report.replace("5.1%", "*"),
                report.replace("6.2%", "6%"), report + _EXTRA,
                report.replace("80,911", "80,718").replace("5.1%", "3.0%")):
        with pytest.raises(ContractError):
            _printed_cells(bad, 2020, "227901025", expanded=True, benchmarks=True)
