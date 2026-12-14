"""Offline, source-pinned PEIMS enrollment by grade. Pending qualification."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import io
import json
from pathlib import Path
import re
from shutil import which
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from .manifest import ContractError
from .native_historical_enrollment import _MASK, _report
from .provenance import ProvenanceStore
from .values import ValueStatus

GradeScope = Literal["campus", "district", "state"]
_SELECTORS = {"campus": "sc", "district": "sd", "state": "ss"}
_HEADER = ("YEAR", "REGION", "COUNTY NAME", "DISTRICT", "DISTRICT NAME", "CAMPUS",
           "CAMPUS NAME", "GRADE GROUP NAME", "GRADE", "ENROLLMENT")
_HEADERS = {
    "campus": _HEADER,
    "district": (*_HEADER[:5], "CHARTER STATUS", "GRADE", "ENROLLMENT"),
    "state": ("YEAR", "GRADE", "ENROLLMENT"),
}
_NOTES = [
    "Ranges (e.g. <10 and <20) indicate counts are not available (masked) to comply with the Family "
    "Educational Rights and Privacy Act (FERPA).",
    "Masked numbers are typically small although larger numbers may be masked to prevent imputation.",
]
_GRADES = ("Early Education", "Pre-kindergarten", "Kindergarten", *(f"Grade {i}" for i in range(1, 13)))
_OLD_LABELS = dict(zip((*_GRADES[:3], *(f"Grade {i:2}" for i in range(1, 13))), _GRADES, strict=True))


@dataclass(frozen=True, slots=True)
class GradeCell:
    campus: str | None
    grade: str
    publisher_grade: str
    raw: str
    line: int | None
    count: int | None
    district: str | None = None

    @property
    def status(self) -> ValueStatus:
        return ValueStatus.SUPPRESSED if self.count is None else ValueStatus.OBSERVED


@dataclass(frozen=True, slots=True)
class GradeReport:
    year: int
    url: str
    downloaded_at: str
    sha256: str
    receipt: str | None
    cells: tuple[GradeCell, ...]
    scope: GradeScope = "campus"
    pdf_page: int | None = None
    pdf_table: int | None = None


CampusGradeReport = GradeReport


def _legacy(path: Path, year: int, raw: bytes, scope: GradeScope = "campus") -> tuple[GradeCell, ...]:
    result = []
    if scope == "state":
        raise ContractError("Statewide grades require the Texas layout")
    for code, place in _report(path, year, scope, "grade", raw=raw).items():
        for label, (token, line) in place.cells.items():
            if label not in _OLD_LABELS:
                raise ContractError(f"Unknown PEIMS grade at line {line}")
            result.append(GradeCell(code if scope == "campus" else None, _OLD_LABELS[label], label, token,
                                    line, None if token == _MASK else int(token),
                                    code if scope == "district" else None))
    return tuple(result)


def _modern(raw: bytes, year: int, scope: GradeScope = "campus") -> tuple[GradeCell, ...]:
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.reader(stream, strict=True)
    period = f"{year - 1}-{year}"
    head = [next(reader, []) for _ in range(5)]
    header = _HEADERS[scope]
    if head[2] != [f"PEIMS Student Enrollment Data for {period}"] or tuple(head[4]) != header:
        raise ContractError(f"Unexpected PEIMS {scope} grade heading for {period}")
    seen = set()
    cells = []
    for row in reader:
        if not row:
            break
        line = reader.line_num
        if len(row) != len(header) or row[0] != period or row[-2] not in _GRADES:
            raise ContractError(f"Invalid PEIMS {scope} grade at line {line}")
        grade, token = row[-2:]
        campus = row[5] if scope == "campus" else None
        district = row[3] if scope == "district" else None
        if ((campus is not None and (not re.fullmatch("[0-9]{9}", campus) or campus[:6] != row[3]))
                or (district is not None and not re.fullmatch("[0-9]{6}", district))):
            raise ContractError(f"Invalid PEIMS {scope} identity at line {line}")
        key = (campus or district, grade)
        if key in seen:
            raise ContractError(f"Duplicate PEIMS {scope} grade at line {line}")
        seen.add(key)
        if re.fullmatch("[0-9]+", token):
            count = int(token)
        elif scope != "state" and re.fullmatch(r"<[1-9][0-9]{0,2}(?:,[0-9]{3})*", token):
            count = None
        else:
            raise ContractError(f"Unknown PEIMS grade count at line {line}")
        cells.append(GradeCell(campus, grade, grade, token, line, count, district))
    notes = [] if scope == "state" else _NOTES
    if not cells or [line for line in stream.read().splitlines() if line] != notes:
        raise ContractError("Missing PEIMS grade rows or unexpected masking notes")
    return tuple(cells)


def _annual_table(page: str, year: int) -> tuple[GradeCell, ...]:
    """Read both panels of TEA Table 10. Each panel compares two school years."""
    previous, current = (f"{end-1}-{end % 100:02d}" for end in (year-1, year))
    lines = page.splitlines()
    if lines.count("Table 10") != 1:
        raise ContractError("Expected one statewide enrollment Table 10")
    start = lines.index("Table 10") + 1
    body = lines[start:start+12]
    if len(body) != 12 or body[:3] != [
        f"Enrollment by Grade, Texas Public Schools, {previous} and {current}",
        f"{previous} {current} {previous} {current}",
        "Grade Number Percent Number Percent Grade Number Percent Number Percent",
    ]:
        raise ContractError(f"Unexpected statewide grade table or periods for {year}")
    count = r"[1-9][0-9]{0,2}(?:,[0-9]{3})+"
    columns = rf" {count} [0-9]+[.][0-9] ({count}) [0-9]+[.][0-9]"
    labels = ("Early education", "Prekindergarten", "Kindergarten", *map(str, range(1, 13)))
    tokens = {}
    for i, line in enumerate(body[3:11]):
        pattern = labels[i] + columns
        if i < 7:
            pattern += " " + labels[i+8] + columns
        match = re.fullmatch(pattern, line)
        if not match:
            raise ContractError(f"Unexpected Table 10 grade row for {year}: {labels[i]}")
        tokens[i] = match[1]
        if i < 7:
            tokens[i+8] = match[2]
    total = re.fullmatch(rf"All grades {count} 100 ({count}) 100", body[11])
    if not total or sum(int(t.replace(",", "")) for t in tokens.values()) != int(total[1].replace(",", "")):
        raise ContractError(f"Inconsistent Table 10 enrollment total for {year}")
    return tuple(GradeCell(None, grade, labels[i], tokens[i], None, int(tokens[i].replace(",", "")))
                 for i, grade in enumerate(_GRADES))


def screen_enrollment_grades(year: int, *, scope: GradeScope, store: ProvenanceStore | None = None,
                             directory: Path | None = None) -> GradeReport:
    """Read one geography and reporting year. Omitted grade rows remain absent.

    For district or campus years ending in 2013 or 2014 supply the retained historical
    inputs directory. Other selections require the original acquisition store.
    The state file is an independent report. No totals are computed.
    """
    if type(year) is not int or year not in range(2013, 2027):
        raise ContractError("Expected a school year ending in 2013 through 2026")
    if not isinstance(scope, str) or scope not in _SELECTORS:
        raise ContractError("Expected scope 'campus', 'district' or 'state'")
    annual = scope == "state" and year <= 2018
    root = files("teadata").joinpath("reference_cases")
    if year <= 2014 and scope != "state":
        if directory is None or store is not None:
            raise ContractError("Supply only directory for the 2013 and 2014 district or campus grade files")
        if scope == "campus":
            registry, name = "campus_october_enrollment.json", f"campus-enrollment-{year}-grade.csv"
        else:
            registry, name = "historical_enrollment.json", f"district-grade-{year}.csv"
        entry = json.loads(root.joinpath(registry).read_bytes())["inputs"][name]
        path = directory / name
        receipt = None
    else:
        if store is None or directory is not None:
            raise ContractError(f"Supply only store for the {year} {scope} grade file")
        entry = json.loads(root.joinpath(f"{scope}_grades.json").read_bytes())[str(year)]
        receipt = entry["receipt"]
        record = store.read_record(receipt)
        dataset = "reference:tea_annual_enrollment" if annual else "peims_student_enrollment_by_grade"
        if (record["kind"] != "acquisition" or record["method"] != "download"
                or record["resolved_year"] != year or record["dataset"] != dataset
                or record["requested_url"] != entry.get("requested_url", entry["url"]) or record["resolved_url"] != entry["url"]
                or record["downloaded_at"] != entry["downloaded_at"]
                or record["artifact"]["sha256"] != entry["sha256"]):
            raise ContractError(f"Wrong {scope} grade receipt for {year}")
        path = store.verify_artifact(entry["sha256"])
    if annual:
        from .native_state_enrollment import _pdf_page

        tool = which("pdftotext")
        if tool is None:
            raise ContractError("The 2013–2018 Texas grade tables require Poppler pdftotext")
        cells = _annual_table(_pdf_page(tool, path, 27), year)
        return GradeReport(year, entry["url"], entry["downloaded_at"], entry["sha256"], receipt,
                           cells, scope, pdf_page=27, pdf_table=10)
    controls = parse_qs(urlsplit(entry["url"]).query, keep_blank_values=True)
    if (controls.get("selsumm") != [_SELECTORS[scope]] or controls.get("grouping") != ["g "]
            or controls.get("endyear") != [str(year)[-2:]]):
        raise ContractError(f"Wrong PEIMS {scope} grade selection for {year}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != entry["sha256"]:
        raise ContractError(f"Wrong {scope} grade file for {year}")
    cells = (_legacy(path, year, raw, scope) if year <= 2018 and scope != "state"
             else _modern(raw, year, scope))
    if {c.grade for c in cells} != set(_GRADES):
        raise ContractError(f"Incomplete statewide grade inventory for {year}")
    return GradeReport(year, entry["url"], entry["downloaded_at"], entry["sha256"], receipt, cells, scope)


def screen_campus_grades(year: int, *, store: ProvenanceStore | None = None,
                         directory: Path | None = None) -> CampusGradeReport:
    """Screen the campus edition with the same rules as screen_enrollment_grades."""
    return screen_enrollment_grades(year, scope="campus", store=store, directory=directory)
