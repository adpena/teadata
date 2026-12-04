"""Prepare the direct 2025–26 ADA county and ESC workbooks."""

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pyarrow as pa

from .financial_leaves import NS, _literal_token, _package, _xml
from .native_acs_county_participation import _county_roster
from .native_geography_enrollment import ProjectedMetric, Projection, _require
from .sof_attendance import SOFAttendanceRevision, read_sof_attendance

FIELD = "refined_ada"
TABLE = "published_area_ada"
DATASETS = {scope: f"tea_{scope}_published_ada" for scope in ("county", "region")}
_ROSTER = "census-geography.txt"
_TEXAS_REPORT = "statewide-sof-47422.json"
_DISTRICT_WORKBOOK = "sof-workbook-2026.xlsx"
_UNIT = Decimal("0.001")
_STATE_VALUE = Decimal("4970459.775")


def _round(value: Decimal) -> Decimal:
    return value.quantize(_UNIT, rounding=ROUND_HALF_UP)


def _latest_column(archive, sheet: str, sheets: dict, strings: list, *, detail: bool):
    document = _xml(archive, sheets[sheet], literal=True)
    grid = document.find(NS + "sheetData")
    _require(grid is not None, f"Missing worksheet data in {sheet}.")
    rows = grid.findall(NS + "row")
    result = []
    for idx, row in enumerate(rows, 1):
        wanted = ("A", "B", "C", "Z") if detail else ("A", "B", "X")
        tokens = {cell.attrib["r"]: _literal_token(cell, strings) for cell in row.findall(NS + "c")}
        columns = tuple(tokens.get(f"{column}{idx}") for column in wanted)
        locator = f"{wanted[-1]}{idx}"
        if idx == 1:
            _require(columns[-1] in {"2025-2026 ADA", "_2025_2026_ADA"} and (not detail or columns[2] == "District"),
                     f"Latest ADA column does not match the reviewed schema in {sheet}.")
        else:
            code, name, *additional = columns
            token = additional[-1]
            _require(isinstance(code, str) and isinstance(name, str)
                     and (token is None or isinstance(token, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token) is not None),
                     f"Unexpected source identity or ADA token at {sheet}!{locator}.")
            result.append((code, name, additional[0] if detail else None, token, idx, locator))
    return result


def replay_area_ada(paths: dict[str, Path]) -> tuple[Projection, ...]:
    witness = json.loads(paths[_TEXAS_REPORT].read_bytes())
    _require(witness["run"] == "47422" and "- generic: NF" in witness["heading"]
             and '- strong: "47422"' in witness["heading"]
             and "- strong: Near Final" in witness["heading"]
             and '      - gridcell "4,970,459.775"' == witness["line_1"][-1],
             "Expected the exact statewide Near Final Line 1 benchmark for run 47422.")
    workbook = read_sof_attendance(paths[_DISTRICT_WORKBOOK], revision=SOFAttendanceRevision.NOVEMBER_2026)
    comparison = {row["district_number"]: _round(row["inputs_dpe_ada_tot_refined"])
                  for row in workbook["inputs_dpe"].to_pylist() if row["inputs_dpe_ada_tot_refined"] is not None}
    _require(sum(comparison.values()) == _STATE_VALUE, "District input totals differ from the published Texas NF benchmark.")
    names = {name.removesuffix(", Texas").upper(): code[-5:]
             for code, name in _county_roster(paths[_ROSTER], 2024).items()}
    _require(len(names) == 254 and "LOVING COUNTY" in names, "Texas Census county reference is incomplete.")
    result = []
    for scope in DATASETS:
        source = f"ada-by-{scope}.xlsx"
        county = scope == "county"
        label = "County" if county else "Region"
        sheet = f"{label} ADA"
        detail = f"District and {label} ADA"
        with ZipFile(paths[source]) as archive:
            sheets, strings = _package(archive, literal=True)
            published = _latest_column(archive, sheet, sheets, strings, detail=False)
            district = _latest_column(archive, detail, sheets, strings, detail=True)
        groups: defaultdict[str, Decimal] = defaultdict(Decimal)
        observed = {}
        detail_ids = set()
        for code, _, identity, token, _, _ in district:
            _require(isinstance(identity, str) and re.fullmatch(r"[0-9]{6}", identity) is not None
                     and identity not in detail_ids, f"Duplicate or invalid district identity in {detail}.")
            detail_ids.add(identity)
            if token is not None:
                value = _round(Decimal(token))
                _require(comparison.get(identity) == value, f"Published area workbook ADA disagrees for {identity}.")
                observed[identity] = value
                groups[code] += value
        _require(len(detail_ids) == 1427 and len(observed) == 1232
                 and comparison.keys() - observed.keys() == {"015809", "015833", "057810", "227821"}
                 and all(comparison[key] == 0 for key in comparison.keys() - observed.keys()),
                 f"Reported district/charter roster or disclosed values differ in {detail}.")
        codes = [code for code, *_ in published]
        _require(len(codes) == len(set(codes)) == (253 if county else 20), f"Published area roster differs in {sheet}.")
        if county:
            _require({name for _, name, *_ in published} == names.keys() - {"LOVING COUNTY"},
                     "Published county names differ from the reviewed FIPS reference.")
        else:
            _require(set(codes) == {f"{number:02}" for number in range(1, 21)}, "Published ESC assignments differ.")
        records = []
        for code, name, _, token, row, locator in published:
            _require(isinstance(token, str) and _round(Decimal(token)) == groups[code],
                     f"Published {scope} total differs from grouped eligible recipients in {sheet}!{locator}.")
            records.append((names[name] if county else code, name.title(), code,
                            Decimal(token), token, row, f"{sheet}!{locator}"))
        _require(sum(_round(record[3]) for record in records) == _STATE_VALUE, "Published area totals differ from the Texas benchmark.")
        identifier = "county_fips" if county else "region_number"
        columns = (identifier, "county_name" if county else "publisher_region_name", "publisher_area_code",
                   FIELD, FIELD + "_raw", "publisher_record", "publisher_locator")
        types = (pa.string(), pa.string(), pa.string(), pa.decimal128(30, 18), pa.string(), pa.int64(), pa.string())
        data = {column: pa.array([row[index] for row in records], type=types[index]) for index, column in enumerate(columns)}
        data[FIELD + "_status"] = pa.array(["observed"] * len(records))
        notes = ("TEA 2025–26 area workbook average daily attendance in attendance equivalents. Published area totals "
                 "reconcile to Texas statewide Summary of Finances Line 1, Near Final run 47422, at three decimal places. "
                 "The source's reporting assignments describe funding recipients.")
        inputs = (source, _TEXAS_REPORT, _DISTRICT_WORKBOOK)
        if county:
            notes += " County labels use Census FIPS. Loving County is unreported."
            inputs += (_ROSTER,)
        result.append(Projection(DATASETS[scope], scope, 2026, inputs, identifier, f"TEA published ADA by {label.lower()}",
            notes, pa.table(data), table_name=TABLE, operation="read_published_area_ada",
            metrics=(ProjectedMetric(FIELD, "2025-2026 ADA" if county else "_2025_2026_ADA", "Published area average daily attendance",
                                     "attendance_equivalent", "decimal"),)))
    return tuple(result)
