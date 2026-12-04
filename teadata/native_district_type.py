"""Replay annual publisher district types without substituting current classifications."""

from __future__ import annotations

from pathlib import Path
import re

from openpyxl import load_workbook
import pyarrow as pa

from .native_geography_enrollment import ProjectedMetric, Projection, _require
from .native_witnesses import _Rows

TYPE_FIELDS = ("tea_district_type_code", "nces_district_type_code", "publisher_charter_flag")
_WORKBOOK_COLUMNS = ("District", "District Number", "TEA District Type", "TEA Description",
                     "NCES District Type", "NCES Description", "Charter School (Y/N)")
_METRICS = tuple(ProjectedMetric(field, code, code, "text", "text")
                 for field, code in zip(TYPE_FIELDS, _WORKBOOK_COLUMNS[2::2], strict=True))
_LOCALE_CODES = {f"{group}{level}" for group in range(1, 5) for level in range(1, 4)}
_QUALIFIED_ROSTERS = {2017: 1203, 2018: 1210, 2019: 1210, 2020: 1212, 2021: 1215,
                      2022: 1218, 2023: 1217, 2024: 1216, 2025: 1219}


def _html_rows(path: Path, year: int) -> list[tuple]:
    raw = path.read_text(encoding="utf-8-sig")
    _require(f"Texas Public School Districts Categorized by Type, {year-1}-{year%100:02d}" in raw,
             "Historical district type title or year changed.")
    rows = _Rows(raw).rows
    header = ["NAME", "DISTRICT", "TYPE", "DESCRIPTION"]
    _require(rows.count(header) == 1, "Historical district type header changed.")
    result = []
    for record, row in enumerate(rows[rows.index(header)+1:], 1):
        if len(row) != 4 or not any(row[1:]):
            continue
        name, identifier, code, definition = row
        _require((code == "I") == (definition == "CHARTER SCHOOL DISTRICTS"), "Historical charter type label changed.")
        result.append((record, name, identifier, code, definition, None, None, None))
    return result


def _workbook_rows(path: Path, year: int, sheet: str) -> list[tuple]:
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            _require(workbook.sheetnames == ["Overview", "Data Dictionary", sheet],
                     "District type workbook sheets changed.")
            title = workbook["Data Dictionary"]["A1"].value
            _require(isinstance(title, str) and f"{year-1}-{year%100:02d}" in title,
                     "District type workbook dictionary year changed.")
            rows = workbook[sheet].values
            _require(next(rows, ()) == _WORKBOOK_COLUMNS, "District type worksheet header changed.")
            return [(index, *row) for index, row in enumerate(rows, 2) if any(cell is not None for cell in row)]
        finally:
            workbook.close()


def replay_district_type(paths: dict[str, Path], sheets: dict[str, str]) -> tuple[Projection, ...]:
    result = []
    for year in range(2013, 2026):
        legacy = str(year) not in sheets
        name = f"district-type-{year}" + (".html" if legacy else ".xlsx")
        rows = _html_rows(paths[name], year) if legacy else _workbook_rows(paths[name], year, sheets[str(year)])
        rows.sort(key=lambda row: row[2])
        identifiers = set()
        for _, label, identifier, code, description, locale, locale_label, charter in rows:
            _require(isinstance(identifier, str) and re.fullmatch("[0-9]{6}", identifier) is not None
                     and identifier != "000000" and identifier not in identifiers and bool(label),
                     "Duplicate or malformed district identifier in annual district type source.")
            _require(code in {"A", "B", "C", "D", "E", "F", "G", "H", "I", "N/A"} and bool(description),
                     "Unknown TEA district type source token.")
            if not legacy:
                _require(str(locale) in _LOCALE_CODES | {"N/A"} and bool(locale_label)
                         and charter in {"Y", "N"} and (code == "N/A" or (code == "I") == (charter == "Y")),
                         "Unknown federal locale or conflicting separately published charter status.")
            identifiers.add(identifier)
        _require(bool(rows) and (year not in _QUALIFIED_ROSTERS or len(rows) == _QUALIFIED_ROSTERS[year]),
                 "Annual district type roster changed.")
        data = {
            "district_number": pa.array([row[2] for row in rows]),
            "publisher_district_name": pa.array([row[1] for row in rows]),
            "publisher_tea_type_description": pa.array([row[4] for row in rows]),
            "publisher_nces_type_description": pa.array([row[6] for row in rows], type=pa.string()),
            "publisher_record": pa.array([row[0] for row in rows], type=pa.int64()),
        }
        for field, index in zip(TYPE_FIELDS, (3, 5, 7), strict=True):
            raw = [str(row[index]) if row[index] is not None else None for row in rows]
            data[field] = pa.array([None if token in (None, "N/A") else token for token in raw], type=pa.string())
            data[f"{field}_raw"] = pa.array(raw, type=pa.string())
            data[f"{field}_status"] = pa.array(
                ["missing" if token is None else "not_applicable" if token == "N/A" else "observed" for token in raw])
        notes = ("Annual TEA type classification based on the source-year districts. The early HTML edition does not "
                 "include an NCES locale or a separate charter flag. Record numbers count table rows after its header."
                 if legacy else "Annual TEA type and NCES locale are distinct classifications. The charter flag is "
                 "copied from its own workbook column, including rows where TEA type is N/A. Record numbers are "
                 f"worksheet rows in {sheets[str(year)]}.")
        result.append(Projection("tea_district_type", "district", year, (name,), "district_number",
                                 "TEA district types", notes, pa.table(data),
                                 table_name="district_type", operation="read_annual_district_type_roster", metrics=_METRICS))
    return tuple(result)
