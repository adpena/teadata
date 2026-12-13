import json
from importlib.resources import files
from urllib.parse import parse_qs, urlsplit

import pytest

from teadata.manifest import ContractError
from teadata.native_campus_grades import _legacy, _modern, screen_campus_grades
from teadata.native_historical_enrollment import _MASK_NOTE
from teadata.values import ValueStatus

_CSV = b"""T E X A S  E D U C A T I O N  A G E N C Y

PEIMS Student Enrollment Data for 2022-2023

YEAR,REGION,COUNTY NAME,DISTRICT,DISTRICT NAME,CAMPUS,CAMPUS NAME,GRADE GROUP NAME,GRADE,ENROLLMENT
2022-2023,10,COLLIN COUNTY,043901,ALLEN ISD,043901001,ALLEN H S,HIGH SCHOOL,Grade 10,"<1,820"
2022-2023,01,TEST COUNTY,001900,TEST,001900001,TEST EL,ELEMENTARY,Grade 1,0

Ranges (e.g. <10 and <20) indicate counts are not available (masked) to comply with the Family Educational Rights and Privacy Act (FERPA).

Masked numbers are typically small although larger numbers may be masked to prevent imputation.
"""


def test_masked_absent_and_observed_zero_are_distinct():
    mask, zero = _modern(_CSV, 2023)
    assert (mask.line, mask.raw, mask.count, mask.status) == (6, "<1,820", None, ValueStatus.SUPPRESSED)
    assert (zero.campus, zero.grade, zero.count, zero.status) == ("001900001", "Grade 1", 0, ValueStatus.OBSERVED)
    assert all(c.grade != "Grade 2" for c in (zero, mask))


@pytest.mark.parametrize("old,new", [
    (b"2022-2023", b"2023-2024"), (b"043901001", b"43901001"), (b"043901,", b"043902,"),
    (b"<1,820", b"<18,20"), (b"<1,820", b"-9999999"), (b"Grade 10", b"Grade 13"),
    (b"FERPA", b"changed"), (b"Grade 1,0", b"Grade 1,"),
    (b"Grade 1,0", b"Grade 1,0\n2022-2023,01,TEST COUNTY,001900,TEST,001900001,TEST EL,ELEMENTARY,Grade 1,12"),
])
def test_modern_invalid_source_fails_closed(old, new):
    with pytest.raises(ContractError):
        _modern(_CSV.replace(old, new), 2023)


@pytest.mark.parametrize("year", [2013, 2016, 2017, 2018])
def test_archived_layout_preserves_publisher_spacing_and_mask(tmp_path, year):
    period = f"{year-1}-{year}"
    group, value = ("Grade Group,", "ELEMENTARY,") if year >= 2017 else ("", "")
    data = (f"\n\nPEIMS Student Enrollment Data for {period}\n\n"
            f"Year,Region,County Name,District Name,District Number,Campus Name,Campus Number,{group}"
            f"Grade Level Name,Enrollment by Grade Level\n"
            f"{period},07,ANDERSON COUNTY,TEST,001900,TEST EL,001900001,{value}Grade  4,-9999999\n"
            f"\n{_MASK_NOTE}\n").encode()
    cell, = _legacy(tmp_path / "grade.csv", year, data)
    assert (cell.grade, cell.publisher_grade, cell.count, cell.line) == ("Grade 4", "Grade  4", None, 6)


def test_exact_source_selection(tmp_path):
    with pytest.raises(ContractError, match="year"):
        screen_campus_grades(2025.0)
    with pytest.raises(ContractError, match="store"):
        screen_campus_grades(2026, directory=tmp_path)
    (tmp_path / "campus-enrollment-2014-grade.csv").write_bytes(_CSV)
    with pytest.raises(ContractError, match="Wrong campus grade file"):
        screen_campus_grades(2014, directory=tmp_path)


def test_registry_selects_statewide_campus_grade_each_year():
    records = json.loads(files("teadata").joinpath("reference_cases/campus_grades.json").read_bytes())
    assert set(records) == {str(y) for y in range(2015, 2027)}
    for year, record in records.items():
        fields = parse_qs(urlsplit(record["url"]).query)
        assert (fields["endyear"], fields["grouping"], fields["selsumm"]) == ([year[-2:]], ["g "], ["sc"])


def test_wrong_acquisition_identity_fails_before_parsing(tmp_path, monkeypatch):
    from teadata.provenance import ProvenanceStore

    store = ProvenanceStore(tmp_path)
    monkeypatch.setattr(store, "read_record", lambda receipt: {
        "kind": "acquisition", "method": "download", "resolved_year": 2026,
        "dataset": "peims_student_enrollment_by_ethnicity",
    })
    with pytest.raises(ContractError, match="Wrong campus grade receipt"):
        screen_campus_grades(2026, store=store)
