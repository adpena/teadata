"""Replay early PEIMS economic status counts with source-specific disclosure."""

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import re
from shutil import which

import pyarrow as pa

from .manifest import ContractError
from .native_geography_enrollment import ProjectedMetric, Projection, _require
from .native_historical_enrollment import _report as historical_enrollment_report
from .native_state_enrollment import _pdf_page

TOTAL = "total_enrollment_count"
ECON = "economically_disadvantaged_count"
DATASETS = {scope: f"{scope}_peims_economic_status" for scope in ("district", "state")}
TABLE = "economic_status"
MASK = "-9999999"
_NOTICE = 'STUDENT COUNTS LESS THAN 5 BUT NOT 0 AND RELATED INFORMATION ARE MASKED WITH "-9999999" IN COMPLIANCE WITH FERPA.'
_CATEGORIES = (
    ("01", "Eligible For Free Meals", "free_meal_eligibility_count"),
    ("02", "Eligible For Reduced-Price Meals", "reduced_price_meal_eligibility_count"),
    ("99", "Other Economically Disadvantaged", "other_economically_disadvantaged_count"),
    ("00", "Not Economically Disadvantaged", "not_economically_disadvantaged_count"),
)
_METRICS = (
    ProjectedMetric(TOTAL, "Total Count", "Total fall enrollment in the economic status report", "count", "integer"),
    ProjectedMetric(ECON, "01 + 02 + 99", "Sum of disclosed PEIMS economic status counts 01, 02 and 99", "count", "integer"),
    *(ProjectedMetric(field, code, label + " Count", "count", "integer") for code, label, field in _CATEGORIES),
)
_STATE_ANCHORS = {2013: (5075840, 3058894), 2014: (5151925, 3096050), 2015: (5232065, 3073300)}


@dataclass(frozen=True, slots=True)
class EconomicStatusRow:
    number: str
    name: str
    charter_status: str
    record: int
    raw_counts: tuple[str, ...]
    percentages: tuple[str, ...]

    @property
    def counts(self) -> tuple[int | None, ...]:
        return tuple(None if token == MASK else int(token) for token in self.raw_counts)

    @property
    def disadvantaged(self) -> int | None:
        components = self.counts[:3]
        return sum(value for value in components if value is not None) if None not in components else None

    @property
    def total(self) -> int | None:
        return self.counts[-1]


def read_economic_status(path: Path, year: int, scope: str) -> dict[str, EconomicStatusRow]:
    district = scope == "district"
    identity = ["Region", "County Name", "District Name", "District Number", "Charter Status"] if district else ["Statewide"]
    headings = [*identity, *(f"{label} {suffix}" for _, label, _ in _CATEGORIES for suffix in ("Count", "Percent")), "Total Count"]
    result: dict[str, EconomicStatusRow] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, skipinitialspace=True)
        _require(next(rows, []) == [f"PEIMS DATA FOR SCHOOL YEAR {year-1}-{year}"]
                 and next(rows, []) == [_NOTICE] and next(rows, []) == headings,
                 f"Unexpected economic status source or masking policy in {path.name}.")
        for source in rows:
            if not source:
                continue
            _require(len(source) == len(headings), f"Unexpected economic status row width in {path.name}.")
            group = source[len(identity):]
            record = rows.line_num
            tokens = tuple(group[::2])
            percentages = tuple(group[1::2])
            _require(all(token == MASK or re.fullmatch(r"[0-9]+", token) for token in tokens)
                     and all(token == MASK or re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?", token) for token in percentages),
                     f"Unknown economic status token in {path.name}, row {record}.")
            if district:
                _, _, name, number, charter_status = source[:len(identity)]
                _require(re.fullmatch(r"[0-9]{6}", number) is not None and bool(name) and bool(charter_status),
                         f"Invalid district identity in {path.name}, row {record}.")
            else:
                _require(source[0] == "All", f"Unexpected Texas row in {path.name}.")
                number, name, charter_status = "TX", "Texas", ""
            entry = EconomicStatusRow(number, name, charter_status, record, tokens, percentages)
            if MASK not in tokens:
                _require(sum(map(int, tokens[:-1])) == int(tokens[-1]),
                         f"Economic status components differ from disclosed total in {path.name}, row {record}.")
            _require(number not in result, f"Duplicate economic status source identity {number}.")
            result[number] = entry
    _require(bool(result) and (district or set(result) == {"TX"}), f"Unexpected {scope} roster in {path.name}.")
    return result


def _reconcile_overlap(paths: dict[str, Path], scope: str) -> None:
    detailed = read_economic_status(paths[f"econ-{scope}-15.csv"], 2015, scope)
    path = paths[f"program-{scope}-15.csv"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for _ in range(6):
            next(stream)
        control = {}
        for row in csv.DictReader(stream):
            if row["YEAR"] is None and row["SCOPE"].startswith(("'-999' and ranges", "Masked numbers are typically small")):
                continue
            identity = row["DISTRICT NUMBER"] if scope == "district" else "TX"
            _require(row["YEAR"] == "2014-2015" and row["SCOPE"] == "STATE"
                     and row["AGGREGATION LEVEL"].lower() == scope and identity not in control,
                     "Invalid 2014–15 published program overlap scope or identity.")
            control[identity] = row["ALL ENROLLMENT"], row["ECONOMICALLY DISADVANTAGED"]
    _require(detailed.keys() == control.keys(), "The 2014–15 economic and program reporting rosters differ.")
    matched: Counter[str] = Counter()
    for identity, detail in detailed.items():
        total, subgroup = control[identity]
        for field, value, cell in ((TOTAL, detail.total, total), (ECON, detail.disadvantaged, subgroup)):
            if value is not None and re.fullmatch(r"[0-9]+", cell):
                _require(value == int(cell), f"The 2014–15 economic and program counts disagree for {identity}, {field}.")
                matched[field] += 1
    expected = (1115, 1123) if scope == "district" else (1, 1)
    _require((matched[TOTAL], matched[ECON]) == expected, f"Published economic status overlap changed for {scope}.")


def _table(rows: dict[str, EconomicStatusRow], key: str) -> pa.Table:
    entries = tuple(rows[number] for number in sorted(rows))
    data = {
        key: pa.array([row.number for row in entries], type=pa.string()),
        "publisher_record": pa.array([row.record for row in entries], type=pa.int64()),
        "publisher_locator": pa.array(["Total Count and economic status codes 01, 02 and 99"] * len(entries)),
    }
    if key == "district_number":
        data["publisher_district_name"] = pa.array([row.name for row in entries])
        data["publisher_charter_status"] = pa.array([row.charter_status for row in entries])
    values = [row.counts for row in entries]
    selectors = {
        TOTAL: ([cells[-1] for cells in values], [row.raw_counts[-1] for row in entries]),
        ECON: ([row.disadvantaged for row in entries], [None] * len(entries)),
    }
    for index, (code, _, field) in enumerate(_CATEGORIES):
        selectors[field] = ([cells[index] for cells in values], [row.raw_counts[index] for row in entries])
        data[f"status_{code}_publisher_percent_raw"] = pa.array([row.percentages[index] for row in entries])
    for name, (counts, tokens) in selectors.items():
        data[name] = pa.array(counts, type=pa.int64())
        data[name + "_raw"] = pa.array(tokens, type=pa.string())
        data[name + "_status"] = pa.array(["suppressed" if count is None else "observed" for count in counts])
    return pa.table(data)


def replay_economic_status(paths: dict[str, Path]) -> tuple[Projection, ...]:
    tool = which("pdftotext")
    if not tool:
        raise ContractError("Economic status source replay requires Poppler pdftotext.")
    publication = "econ-annual-2015.pdf"
    pdf = _pdf_page(tool, paths[publication], 22)
    _require("Table 7" in pdf and all(re.search(rf"{year-1}-{year%100:02d}\s+{count:,}\s+", pdf)
                                     for year, (_, count) in _STATE_ANCHORS.items()),
             "The official enrollment report does not confirm the historical economic status totals.")
    result = []
    for scope in DATASETS:
        _reconcile_overlap(paths, scope)
        for year in (2013, 2014):
            suffix = year % 100
            name = f"econ-{scope}-{suffix}.csv"
            notes = (f"Fall PEIMS enrollment, {year-1}–{suffix:02d}. The economically disadvantaged count "
                     "adds disclosed free meal, reduced price meal and other economic disadvantage counts. "
                     "Shares use the disclosed fall total from the same report. Masked counts remain masked. "
                     "The two source series agree where both disclose figures in the 2014–15 overlap.")
            names = (name, f"econ-method-{suffix}.html", f"econ-{scope}-15.csv", f"program-{scope}-15.csv", "econ-method-15.html", publication)
            rows = read_economic_status(paths[name], year, scope)
            if scope == "state":
                entry = rows["TX"]
                _require((entry.total, entry.disadvantaged) == _STATE_ANCHORS[year],
                         f"State economic status figures differ from TEA's enrollment report for {year}.")
            else:
                gender = f"district-gender-{year}.csv"
                names += (gender,)
                independent = historical_enrollment_report(paths[gender], year, scope, "gender")
                _require(rows.keys() == independent.keys(), f"Economic status district roster differs in {year}.")
                for key, row in rows.items():
                    total = independent[key].total
                    _require(total is None or row.total is None or row.total == total,
                             f"Disclosed district enrollment counts differ for {key} in {year}.")
            identifier = "state_code" if scope == "state" else "district_number"
            result.append(Projection(DATASETS[scope], scope, year, names, identifier,
                f"PEIMS economically disadvantaged student status by {scope}", notes, _table(rows, identifier),
                table_name=TABLE, operation="read_peims_economic_status", metrics=_METRICS))
    return tuple(result)
