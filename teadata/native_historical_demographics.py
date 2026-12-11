"""Project original historical PEIMS ethnicity and English learner counts."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import re
from shutil import which

import pyarrow as pa

from .native_geography_enrollment import ProjectedMetric, Projection, _require
from .native_historical_enrollment import _report
from .native_state_enrollment import _pdf_page
from .native_witnesses import _Rows

ETHNICITY_FIELDS = {
    "Black or African American": "black_or_african_american_count",
    "American Indian or Alaska Native": "american_indian_or_alaska_native_count",
    "Asian": "asian_count",
    "Hispanic": "hispanic_count",
    "Native Hawaiian/Other or Pacific Islander": "native_hawaiian_or_pacific_islander_count",
    "White": "white_count",
    "Two or More Races": "two_or_more_races_count",
}
ENGLISH_LEARNER = "emergent_bilingual_count"
_GRADES = ("EE", "PK", "KG", *(f"{grade:02d}" for grade in range(1, 13)))
_EL_CATEGORY = "A. ELs IDENTIFIED"
_EL_TOTALS = {2013: 864682, 2014: 900476, 2015: 949074}
_EL_DISCLOSED = {2013: (1124, 179), 2014: (1122, 195), 2015: (1114, 214)}
_DISTRICT_COUNTS = {2013: 1228, 2014: 1227, 2015: 1219, 2016: 1207, 2017: 1203, 2018: 1200}
_DISTRICT_TOTAL_MATCHES = {2013: 295, 2014: 313, 2015: 324, 2016: 322, 2017: 320, 2018: 331}
_MASKED_EL = {"-999", "-9999999"}


@dataclass(frozen=True, slots=True)
class Count:
    raw: str | None
    value: int | None
    record: int | None


class _EnrollmentRows(_Rows):
    def handle_starttag(self, tag, attrs):
        # The archived SAS table omits closing tags between its category rows.
        if tag == "tr" and self.row is not None:
            self.handle_endtag("tr")
        super().handle_starttag(tag, attrs)


def _counts(table: dict[str, pa.Array], field: str, entries: list[Count]) -> None:
    table[field] = pa.array([item.value for item in entries], type=pa.int64())
    table[f"{field}_raw"] = pa.array([item.raw for item in entries], type=pa.string())
    table[f"{field}_status"] = pa.array(["missing" if item.record is None else
                                      "observed" if item.value is not None else "suppressed" for item in entries])
    table[f"{field}_publisher_record"] = pa.array([item.record for item in entries], type=pa.int64())


def _race_pdf(path: Path, tool: str) -> dict[int, dict[str, int]]:
    page = _pdf_page(tool, path, 20)
    _require("Table 4" in page and "Enrollment by Race/Ethnicity" in page, "Texas ethnicity control table changed.")
    results = {}
    for year in _DISTRICT_COUNTS:
        printed = f"{year-1}-{year%100:02d}"
        rows = [line.split() for line in page.splitlines() if line.strip().startswith(printed+" ")]
        _require(len(rows) == 2 and tuple(map(len, rows)) == (11, 5), "Texas ethnicity PDF row changed.")
        results[year] = dict(zip(ETHNICITY_FIELDS, (int(token.replace(",", "")) for row in rows for token in row[1::2]),
                                 strict=True))
    return results


def _race_state(path: Path, year: int, expected: dict[str, int]) -> dict[str, Count]:
    html = path.read_text(encoding="utf-8-sig")
    _require(f"Enrollment Report_Statewide_Ethnicity_{year-1}-{year}" in html and "Statewide Totals" in html,
             "Unexpected historical statewide ethnicity scope or year.")
    rows = _EnrollmentRows(html).rows
    heading = ["Ethnicity", "Student Count"]
    _require(rows.count(heading) == 1, "Unexpected historical statewide ethnicity header.")
    rows = rows[rows.index(heading)+1:]
    _require(len(rows) == 8 and all(len(row) == 2 for row in rows), "Historical statewide ethnicity layout changed.")
    values = {label: Count(token, int(token.replace(",", "")), ordinal)
              for ordinal, (label, token) in enumerate(rows, 1)}
    total = values.pop("Total All Ethnicities", None)
    _require(total is not None and set(values) == set(expected)
             and {label: item.value for label, item in values.items()} == expected
             and total.value == sum(expected.values()), "Statewide HTML ethnicity values differ from TEA's annual report.")
    return values


def replay_ethnicity(paths: dict[str, Path], tool: str) -> tuple[Projection, ...]:
    annual = "annual-enrollment-2019.pdf"
    controls = _race_pdf(paths[annual], tool)
    metrics = tuple(ProjectedMetric(field, label, f"{label} fall enrollment", "count", "integer")
                    for label, field in ETHNICITY_FIELDS.items())
    projections = []
    for year, district_count in _DISTRICT_COUNTS.items():
        for scope in ("district", "state"):
            name = f"race-{scope}-{year}" + (".csv" if scope == "district" else ".html")
            inputs = (name, annual)
            metadata: dict[str, pa.Array] = {}
            if scope == "state":
                state = _race_state(paths[name], year, controls[year])
                data = {"TX": state}
                key = "state_code"
            else:
                districts = _report(paths[name], year, scope, "ethnicity")
                _require(len(districts) == district_count
                         and all(row.cells.keys() == ETHNICITY_FIELDS.keys() for row in districts.values()),
                         "Historical district ethnicity roster or category set changed.")
                control = f"race-control-gender-{year}.csv"
                independent = _report(paths[control], year, scope, "gender")
                _require(districts.keys() == independent.keys(), "District ethnicity and gender rosters differ.")
                totals = [(row.total, independent[number].total) for number, row in districts.items()]
                matched = [(race, gender) for race, gender in totals if race is not None and gender is not None]
                _require(len(matched) == _DISTRICT_TOTAL_MATCHES[year] and all(race == gender for race, gender in matched),
                         "Disclosed historical district totals differ between ethnicity and gender reports.")
                inputs += (control,)
                data = {number: {label: Count(token, None if token == "-9999999" else int(token), record)
                                 for label, (token, record) in districts[number].cells.items()}
                        for number in sorted(districts)}
                metadata["publisher_district_name"] = pa.array([districts[number].name for number in data])
                metadata["publisher_charter_status"] = pa.array([districts[number].charter_status for number in data])
                key = "district_number"
            table = {key: pa.array(list(data)), **metadata}
            for label, field in ETHNICITY_FIELDS.items():
                _counts(table, field, [row[label] for row in data.values()])
            record_note = ("Statewide counts come from the published HTML table, which labels its total correctly. "
                           "The record locator counts data rows after the HTML header." if scope == "state" else
                           "District counts come from the published CSV. -9999999 remains suppressed. "
                           "The record locator is the original CSV line.")
            projections.append(Projection(f"{scope}_peims_historical_ethnicity", scope, year,
                inputs, key, "PEIMS October enrollment by ethnicity",
                "Seven mutually exclusive publisher categories. " + record_note, pa.table(table),
                table_name="ethnicity", operation="read_historical_peims_ethnicity", metrics=metrics))
    return tuple(projections)


def _read_el(path: Path, year: int, scope: str) -> dict[str, tuple[Count, tuple[str, ...]]]:
    district = scope == "district"
    region = ["DISTRICT NUMBER", "DISTRICT NAME", "CHARTER STATUS", "REGION"] if district else []
    heading = ["YEAR", *region, "CATEGORY", *_GRADES]
    period = f"{year-1}-{year}"
    values = {}
    seen_masks = False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = [next(rows, []) for _ in range(11)]
        _require(header[4] == ["EL Students by Category and Grade"] and header[6] == [f"PEIMS Data {period}"]
                 and header[8] == ["Statewide by District" if district else "Statewide"] and header[10] == heading,
                 "Historical English learner report header changed.")
        for row in rows:
            if len(row) == 1 and row[0].startswith("-999 indicates counts or percentages are not available"):
                seen_masks = True
                continue
            if not row or (len(row) == 1 and row[0].startswith("Masked numbers are typically small")):
                continue
            _require(not seen_masks and len(row) == len(heading) and row[0] == period,
                     "Unexpected English learner data row.")
            if row[len(region)+1] != _EL_CATEGORY:
                continue
            code = row[1] if district else "TX"
            tokens = tuple(row[-len(_GRADES):])
            _require(code not in values and (not district or re.fullmatch("[0-9]{6}", code) is not None)
                     and all(token in _MASKED_EL or re.fullmatch("[0-9]+", token) for token in tokens),
                     "Invalid or duplicate English learner cell.")
            count = None if _MASKED_EL.intersection(tokens) else sum(map(int, tokens))
            values[code] = Count(None, count, rows.line_num), tokens
    expected = _EL_DISCLOSED[year] if district else (1, 1)
    _require(seen_masks and (len(values), sum(item.value is not None for item, _ in values.values())) == expected,
             "Historical English learner coverage or masking policy changed.")
    if not district:
        _require(values["TX"][0].value == _EL_TOTALS[year], "Statewide English learner total changed.")
    return values


def _el_overlap(path: Path, classified: dict[str, tuple[Count, tuple[str, ...]]], scope: str) -> None:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for _ in range(6):
            next(stream)
        observed = {}
        for row in csv.DictReader(stream):
            if not row["YEAR"]:
                continue
            code = row["DISTRICT NUMBER"] if scope == "district" else "TX"
            _require(row["YEAR"] == "2014-2015" and row["AGGREGATION LEVEL"] == scope.upper()
                     and row["SCOPE"] == "STATE" and code not in observed, "English learner overlap scope changed.")
            observed[code] = row["EMERGENT BILINGUAL/ENGLISH LEARNER"]
    _require(classified.keys() <= observed.keys(), "English learner overlap reporting entities changed.")
    matched = Counter()
    for code, (count, _) in classified.items():
        control = observed[code]
        if count.value is not None and re.fullmatch("[0-9]+", control):
            _require(count.value == int(control), f"English learner overlap differs for {code}.")
            matched["count"] += 1
    _require(matched["count"] == (214 if scope == "district" else 1), "English learner overlap coverage changed.")


def replay_english_learners(paths: dict[str, Path], tool: str) -> tuple[Projection, ...]:
    annual = "annual-enrollment-2019.pdf"
    page = _pdf_page(tool, paths[annual], 37)
    _require("Table 14" in page and all(
        any(line.strip().startswith(f"{year-1}-{year%100:02d} ") and line.split()[-2].replace(",", "") == str(count)
            for line in page.splitlines()) for year, count in _EL_TOTALS.items()),
        "Annual enrollment report differs from the statewide historical English learner values.")
    projections = []
    metric = ProjectedMetric(ENGLISH_LEARNER, _EL_CATEGORY, "Students identified as English learners", "count", "integer")
    for scope in ("district", "state"):
        newer = f"eb-{scope}-15.csv"
        program = f"program-{scope}-15.csv"
        _el_overlap(paths[program], _read_el(paths[newer], 2015, scope), scope)
        for year in (2013, 2014):
            name = f"eb-{scope}-{year%100:02d}.csv"
            rows = _read_el(paths[name], year, scope)
            key = "district_number" if scope == "district" else "state_code"
            table = {key: pa.array(sorted(rows))}
            ordered = [rows[number] for number in sorted(rows)]
            _counts(table, ENGLISH_LEARNER, [count for count, _ in ordered])
            for column, grade in enumerate(_GRADES):
                table[f"grade_{grade.lower()}_raw"] = pa.array([tokens[column] for _, tokens in ordered])
            projections.append(Projection(f"{scope}_peims_historical_english_learners", scope, year,
                (name, newer, program, annual), key, "PEIMS students identified as English learners",
                "Fall PEIMS report A. ELs IDENTIFIED. Counts sum the published EE through grade 12 cells only where all "
                "are disclosed. Masked grade cells and absent district rows remain distinct. The 2014–15 overlap "
                "matches disclosed counts in the primary student program report.",
                pa.table(table), table_name="english_learners", operation="read_historical_peims_english_learners",
                metrics=(metric,)))
    return tuple(projections)


def historical_demographics(paths: dict[str, Path]) -> tuple[Projection, ...]:
    tool = which("pdftotext")
    if tool is None:
        raise RuntimeError("Historical PEIMS qualification requires Poppler pdftotext.")
    return (*replay_ethnicity(paths, tool), *replay_english_learners(paths, tool))
