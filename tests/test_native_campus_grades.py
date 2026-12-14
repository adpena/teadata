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


def test_district_grade_identity_and_disclosure():
    raw = _CSV.replace(b"CAMPUS,CAMPUS NAME,GRADE GROUP NAME", b"CHARTER STATUS")
    raw = raw.replace(b"043901001,ALLEN H S,HIGH SCHOOL", b"ISD")
    raw = raw.replace(b"001900001,TEST EL,ELEMENTARY", b"OPEN ENROLLMENT CHARTER")
    mask, zero = _modern(raw, 2023, "district")
    assert mask.district == "043901" and mask.campus is None and mask.raw == "<1,820"
    assert zero.district == "001900" and zero.count == 0
    with pytest.raises(ContractError, match="identity"):
        _modern(raw.replace(b"001900", b"1900"), 2023, "district")
    with pytest.raises(ContractError, match="heading"):
        _modern(raw, 2023, "state")


def test_state_grade_uses_no_entity_identifier_or_footer():
    raw = b"\n\nPEIMS Student Enrollment Data for 2025-2026\n\nYEAR,GRADE,ENROLLMENT\n2025-2026,Grade 12,394642\n"
    cell, = _modern(raw, 2026, "state")
    assert (cell.campus, cell.district, cell.grade, cell.count) == (None, None, "Grade 12", 394642)
    with pytest.raises(ContractError, match="Duplicate"):
        _modern(raw + b"2025-2026,Grade 12,5467642\n", 2026, "state")
    with pytest.raises(ContractError, match="count"):
        _modern(raw.replace(b"394642", b"<10"), 2026, "state")


# TEA Enrollment in Texas Public Schools 2017–18, PDF page 27, Table 10.
_PAGE = """Table 10
Enrollment by Grade, Texas Public Schools, 2016-17 and 2017-18
2016-17 2017-18 2016-17 2017-18
Grade Number Percent Number Percent Grade Number Percent Number Percent
Early education 23,248 0.4 23,998 0.4 6 398,155 7.4 402,596 7.5
Prekindergarten 224,810 4.2 232,177 4.3 7 396,117 7.4 402,472 7.5
Kindergarten 372,011 6.9 371,618 6.9 8 392,366 7.3 398,598 7.4
1 395,805 7.4 388,637 7.2 9 431,745 8.1 432,951 8.0
2 408,817 7.6 394,362 7.3 10 395,334 7.4 397,209 7.4
3 412,759 7.7 409,974 7.6 11 363,933 6.8 371,871 6.9
4 411,095 7.7 413,819 7.7 12 332,767 6.2 345,014 6.4
5 400,165 7.5 414,386 7.7
All grades 5,359,127 100 5,399,682 100
"""


def test_texas_uses_current_year_of_both_panels_and_never_emits_total_as_grade():
    from teadata.native_campus_grades import _annual_table

    cells = _annual_table(_PAGE, 2018)
    assert len(cells) == 15 and cells[0].count == 23998 and cells[7].count == 414386
    assert cells[8].count == 402596
    last = cells[-1]
    assert (last.grade, last.raw, last.count, last.line) == ("Grade 12", "345,014", 345014, None)


@pytest.mark.parametrize("old,new", [
    ("2017-18", "2018-19"), ("12 332,767", "11 332,767"), ("345,014", "5,399,682"),
    ("Table 10", "Table 10\nTable 10"), ("All grades", "12"), ("23,998", "23,99"),
])
def test_state_grade_rejects_wrong_year_label_and_total(old, new):
    from teadata.native_campus_grades import _annual_table

    with pytest.raises(ContractError):
        _annual_table(_PAGE.replace(old, new), 2018)


def test_no_scope_guess_or_cross_edition_fallback(tmp_path):
    from teadata.native_campus_grades import screen_enrollment_grades

    with pytest.raises(ContractError, match="scope"):
        screen_enrollment_grades(2026, scope="county")
    with pytest.raises(ContractError, match="store"):
        screen_enrollment_grades(2013, scope="state", directory=tmp_path)
    with pytest.raises(ContractError, match="directory"):
        screen_enrollment_grades(2013, scope="district")


def test_grade_control_inventory_by_period_and_scope():
    root = files("teadata").joinpath("reference_cases")
    for scope, first, selector in (("state", 2013, "ss"), ("district", 2015, "sd")):
        entries = json.loads(root.joinpath(f"{scope}_grades.json").read_bytes())
        assert set(entries) == {str(y) for y in range(first, 2027)}
        for year, entry in entries.items():
            if scope == "state" and int(year) <= 2018:
                assert entry["url"].endswith(f"{int(year)-1}-{year[-2:]}.pdf")
                continue
            query = parse_qs(urlsplit(entry["url"]).query)
            assert (query["endyear"], query["selsumm"], query["grouping"]) == ([year[-2:]], [selector], ["g "])
