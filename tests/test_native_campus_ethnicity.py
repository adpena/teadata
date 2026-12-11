import csv

import pytest

from teadata.manifest import ContractError
from teadata.native_campus_ethnicity import ETHNICITY_FIELDS, _controls, _projection
from teadata.native_historical_demographics import Count, _counts
from teadata.native_historical_enrollment import _MASK_NOTE, _report


def _fixture(tmp_path, year):
    period = f"{year-1}-{year}"
    report = tmp_path / f"campus-enrollment-{year}-ethnicity.csv"
    method = tmp_path / f"peims-about-{year}.html"
    method.write_text(f"{period} October outside membership masked at bottom of each report")
    grouped = year >= 2017
    with report.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerows([[], [], [f"PEIMS Student Enrollment Data for {period}"], [],
                          ["Year", "Region", "County Name", "District Name", "District Number",
                           "Campus Name", "Campus Number", *(["Grade Group"] if grouped else []),
                           "Ethnicity Name", "Enrollment by Ethnicity"]])
        for campus in ("001902001", "001902002"):
            for label in ETHNICITY_FIELDS:
                if label == "Asian" and campus.endswith("1"):
                    continue
                writer.writerow([period, "07", "ANDERSON COUNTY", "District", "001902", "School", campus,
                                 *(["HIGH SCHOOL"] if grouped else []), label,
                                 {"Hispanic": "0", "White": "-9999999"}.get(label, "10")])
        writer.writerow([_MASK_NOTE])
    return {p.name: p for p in (report, method)}, report


@pytest.mark.parametrize("year", [2013, 2016, 2017, 2018])
def test_pivot_preserves_reported_zero_mask_and_omission(tmp_path, year):
    sources, report = _fixture(tmp_path, year)
    controls = _controls(_report(report, year, "campus", "ethnicity"))
    projection = _projection(sources, year, {"checks": controls})
    first, second = projection.table.to_pylist()
    assert first["campus_number"] == "001902001"
    assert first["hispanic_count"] == 0 and first["hispanic_count_raw"] == "0"
    assert first["hispanic_count_publisher_record"] == 8
    assert first["white_count"] is None and first["white_count_status"] == "suppressed"
    assert first["white_count_raw"] == "-9999999" and first["white_count_publisher_record"] == 10
    assert first["asian_count_status"] == "missing"
    assert all(first["asian_count" + suffix] is None for suffix in ("", "_raw", "_publisher_record"))
    assert second["asian_count"] == 10
    assert ("publisher_grade_group" in first) == (year >= 2017)
    assert f"Enrollment by Ethnicity in column {10 if year >= 2017 else 9}" in projection.notes
    with pytest.raises(ContractError, match="controls"):
        _projection(sources, year, {"checks": controls | {"district_groups": 0}})


@pytest.mark.parametrize(("old", "new", "diagnostic"), [
    ("Grade Group,", "", "heading"), ("HIGH SCHOOL", "ELEMENTARY", "Conflicting"),
    ("Hispanic", "Unknown", "categories"),
    ("001902001", "001903001", "Unknown campus"), ("-9999999", "-999", "count token"),
    ("White", "Hispanic", "duplicate"),
])
def test_inconsistent_group_or_unreviewed_source_fails(tmp_path, old, new, diagnostic):
    sources, report = _fixture(tmp_path, 2017)
    checks = _controls(_report(report, 2017, "campus", "ethnicity"))
    report.write_text(report.read_text().replace(old, new, 1))
    with pytest.raises(ContractError, match=diagnostic):
        _projection(sources, 2017, {"checks": checks})


def test_component_based_learner_counts_can_have_no_single_raw_token():
    columns = {}
    _counts(columns, "learner", [Count(None, 10, 8), Count(None, None, 9)])
    assert columns["learner_status"].to_pylist() == ["observed", "suppressed"]
