"""Reconcile historical PEIMS October enrollment with publisher control reports."""

from collections import Counter
import csv
from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from shutil import which

import pyarrow as pa

from .manifest import ContractError
from .native_acs_county_participation import _county_roster
from .native_geography_enrollment import COUNTY, FIELD, Projection, _require
from .native_state_enrollment import _count_column, _pdf_page

DISTRICT = "peims_district_october_enrollment"
DISTRICT_FIELD = "total_enrollment_count"
COUNTY_YEARS = range(2013, 2019)
DISTRICT_YEARS = range(2013, 2015)
STATE_REPORT = "esc-2025-26.pdf"
ROSTER = "census-geography.txt"

_MASK = "-9999999"
_MASK_NOTE = (
    'STUDENT COUNTS LESS THAN 5 BUT NOT 0 AND RELATED INFORMATION ARE MASKED WITH ""-9999999"" '
    'IN COMPLIANCE WITH FERPA.'
)
_COLUMNS = {
    "gender": ("Gender Name", "Enrollment by Gender"),
    "grade": ("Grade Level Name", "Enrollment by Grade Level"),
    "ethnicity": ("Ethnicity Name", "Enrollment by Ethnicity"),
}
_GENDERS = ("Female", "Male")


@dataclass(slots=True)
class ReportingPlace:
    region: str
    name: str
    county: str
    charter_status: str
    cells: dict[str, tuple[str, int]] = field(default_factory=dict)

    grade_group: str = ""

    @property
    def total(self) -> int | None:
        tokens = [token for token, _ in self.cells.values()]
        return None if _MASK in tokens else sum(map(int, tokens))


def _report(path: Path, year: int, scope: str, grouping: str, *,
            raw: bytes | None = None) -> dict[str, ReportingPlace]:
    period = f"{year - 1}-{year}"
    district = scope == "district"
    campus = scope == "campus"
    headers = ["Year", "Region", "County Name"]
    if district:
        headers.extend(("District Name", "District Number", "Charter Status"))
    if campus:
        headers.extend(("District Name", "District Number", "Campus Name", "Campus Number"))
    grouped = campus and grouping in {"ethnicity", "grade"} and year in (2017, 2018)
    if grouped:
        headers.append("Grade Group")
    headers.extend(_COLUMNS[grouping])
    result: dict[str, ReportingPlace] = {}
    split_counties: set[str] = set()
    countywide: set[str] = set()
    ignored: set[tuple[str, str, str]] = set()
    seen_mask_note = False
    with (path.open(encoding="utf-8-sig", newline="") if raw is None else
          io.StringIO(raw.decode("utf-8-sig"), newline="")) as stream:
        rows = csv.reader(stream)
        preamble = [next(rows, []) for _ in range(5)]
        _require(preamble[2] == [f"PEIMS Student Enrollment Data for {period}"] and preamble[4] == headers,
                 f"Unexpected historical PEIMS report heading in {path.name}.")
        for row in rows:
            if not row:
                continue
            if row == [_MASK_NOTE]:
                _require(not seen_mask_note, f"Duplicate PEIMS masking note in {path.name}.")
                seen_mask_note = True
                continue
            _require(not seen_mask_note and len(row) == len(headers) and row[0] == period,
                     f"Unexpected PEIMS data record {rows.line_num} in {path.name}.")
            region, publisher_county = row[1:3]
            category, token = row[-2:]
            _require(bool(category) and (token == _MASK or re.fullmatch(r"[0-9]+", token) is not None),
                     f"Unknown PEIMS count token at record {rows.line_num} in {path.name}.")
            county, separator, suffix = publisher_county.partition("/")
            regional = re.fullmatch(r"0[1-9]|1[0-9]|20", region) is not None
            _require(county.endswith(" COUNTY"), f"Unknown county at record {rows.line_num} in {path.name}.")
            if campus:
                district_name, district_id, name, key = row[3:7]
                charter_status = ""
                _require(regional and not separator and bool(name) and bool(district_name)
                         and re.fullmatch(r"[0-9]{6}", district_id) is not None
                         and re.fullmatch(r"[0-9]{9}", key) is not None and key.startswith(district_id),
                         f"Unknown campus at record {rows.line_num} in {path.name}.")
            elif district:
                name, key, charter_status = row[3:6]
                _require(regional and not separator and bool(name) and re.fullmatch(r"[0-9]{6}", key) is not None
                         and bool(charter_status), f"Unknown district at record {rows.line_num} in {path.name}.")
            else:
                _require((regional and (not suffix or suffix == region)) or (region == "AL" and suffix == "ALL"),
                         f"Unexpected county reporting scope at record {rows.line_num} in {path.name}.")
                if separator and suffix != "ALL":
                    cell = (county, region, category)
                    _require(cell not in ignored, f"Duplicate PEIMS regional county cell in {path.name}.")
                    ignored.add(cell)
                    split_counties.add(county)
                    continue
                if suffix == "ALL":
                    countywide.add(county)
                name = key = county
                charter_status = ""
            grade_group = row[7] if grouped else ""
            if grouped:
                _require(grade_group in {"ELEMENTARY", "HIGH SCHOOL", "MIDDLE SCHOOL", "ELEMENTARY / SECONDARY",
                                         "JUNIOR HIGH SCHOOL", "OTHER GRADE GROUP"},
                         f"Unknown grade group at record {rows.line_num} in {path.name}.")
            place = result.setdefault(key, ReportingPlace(region, name, county, charter_status, grade_group=grade_group))
            _require((place.region, place.name, place.county, place.charter_status)
                     == (region, name, county, charter_status) and category not in place.cells
                     and place.grade_group == grade_group,
                     f"Conflicting or duplicate PEIMS observations at record {rows.line_num} in {path.name}.")
            place.cells[category] = token, rows.line_num
    _require(seen_mask_note and split_counties == countywide, f"Missing historical PEIMS reporting evidence in {path.name}.")
    return result


def _table(
    places: dict[str, ReportingPlace], codes: dict[str, str], scope: str,
) -> pa.Table:
    district = scope == "district"
    count = DISTRICT_FIELD if district else FIELD
    key_column = "district_number" if district else "county_fips"
    ordered = sorted(places, key=codes.__getitem__)
    series = [places[key] for key in ordered]
    totals = [place.total for place in series]
    columns = {
        key_column: pa.array([codes[key] for key in ordered], type=pa.string()),
        "county_name": pa.array([place.county.title() for place in series], type=pa.string()),
        count: pa.array(totals, type=pa.int64()),
        count + "_status": pa.array(["observed" if total is not None else "suppressed" for total in totals],
                                   type=pa.string()),
        count + "_raw": pa.array([None] * len(series), type=pa.string()),
        "publisher_record": pa.array([None] * len(series), type=pa.int64()),
        "publisher_locator": pa.array([
            f"{place.name}, gender records " + ", ".join(str(place.cells[group][1]) for group in _GENDERS)
            for place in series
        ], type=pa.string()),
    }
    for group in _GENDERS:
        columns[group.lower() + "_publisher_raw"] = pa.array([place.cells[group][0] for place in series])
        columns[group.lower() + "_publisher_record"] = pa.array([place.cells[group][1] for place in series])
    if district:
        columns["publisher_district_name"] = pa.array([place.name for place in series])
        columns["publisher_charter_status"] = pa.array([place.charter_status for place in series])
    return pa.table(columns)


def replay_historical_enrollment(paths: dict[str, Path]) -> tuple[Projection, ...]:
    tool = which("pdftotext")
    if not tool:
        raise ContractError("Historical enrollment source replay requires Poppler pdftotext.")
    texas = _count_column(_pdf_page(tool, paths[STATE_REPORT], 18), 2, 1988)
    county_codes = {name.removesuffix(", Texas").upper(): code[-5:]
                    for code, name in _county_roster(paths[ROSTER], 2024).items()}
    _require(len(county_codes) == 254 and "LOVING COUNTY" in county_codes, "Invalid Texas county FIPS reference.")
    projections: list[Projection] = []
    for scope, years in (("county", COUNTY_YEARS), ("district", DISTRICT_YEARS)):
        for year in years:
            county = scope == "county"
            groups = ("gender", "grade", "ethnicity") if county else ("gender", "grade")
            names = tuple(f"{scope}-{group}-{year}.csv" for group in groups)
            gender, *controls = (_report(paths[name], year, scope, group)
                                 for name, group in zip(names, groups, strict=True))
            _require(all(set(place.cells) == set(_GENDERS) for place in gender.values()),
                     f"Historical PEIMS gender categories are incomplete for {scope}, {year}.")
            for control in controls:
                _require(gender.keys() == control.keys(), f"Historical PEIMS {scope} rosters differ in {year}.")
                for key, place in control.items():
                    original = gender[key]
                    _require((place.region, place.name, place.county, place.charter_status)
                             == (original.region, original.name, original.county, original.charter_status),
                             f"Historical PEIMS {scope} identity differs for {key} in {year}.")
                    _require(place.total is None or original.total is None or place.total == original.total,
                             f"Unmasked historical PEIMS counts differ for {key} in {year}.")
            if county:
                _require(gender.keys() == county_codes.keys() - {"LOVING COUNTY"}
                         and all(place.total is not None for place in gender.values())
                         and sum(place.total or 0 for place in gender.values()) == int(texas[year].replace(",", "")),
                         f"Historical county totals do not match the published Texas count in {year}.")
                names += (STATE_REPORT, ROSTER)
                codes = county_codes
                notes = ("TEA publishes countywide rows for counties crossing ESC boundaries. "
                         "Loving County is absent. County codes use the Census FIPS reference.")
            else:
                status_counts = Counter(place.charter_status for place in gender.values())
                _require(len(gender) == {2013: 1228, 2014: 1227}[year] and status_counts["OPEN ENROLLMENT CHARTER"] == 202
                         and sum(place.total is None for place in gender.values()) == 1,
                         f"Historical district or charter roster differs in {year}.")
                codes = {key: key for key in gender}
                notes = ("The publisher's district and charter roster, district names and charter status apply to "
                         "this year. A masked component leaves the district total suppressed.")
            notes = ("Texas public school students enrolled on the last Friday in October. Totals sum the two "
                     "published gender cells. We cross-checked complete cells in separate PEIMS tabulations. " + notes)
            projections.append(Projection(COUNTY if county else DISTRICT, scope, year, names,
                "county_fips" if county else "district_number", f"PEIMS October enrollment by reporting {scope}",
                notes, _table(gender, codes, scope), FIELD if county else DISTRICT_FIELD, "Enrollment by Gender"))
    return tuple(projections)
