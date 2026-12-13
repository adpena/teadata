"""Offline, source-pinned PEIMS campus enrollment by grade. Pending qualification."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import io
import json
from pathlib import Path
import re

from .manifest import ContractError
from .native_historical_enrollment import _MASK, _report
from .provenance import ProvenanceStore
from .values import ValueStatus

_HEADER = ("YEAR", "REGION", "COUNTY NAME", "DISTRICT", "DISTRICT NAME", "CAMPUS",
           "CAMPUS NAME", "GRADE GROUP NAME", "GRADE", "ENROLLMENT")
_NOTES = [
    "Ranges (e.g. <10 and <20) indicate counts are not available (masked) to comply with the Family "
    "Educational Rights and Privacy Act (FERPA).",
    "Masked numbers are typically small although larger numbers may be masked to prevent imputation.",
]
_GRADES = ("Early Education", "Pre-kindergarten", "Kindergarten", *(f"Grade {i}" for i in range(1, 13)))
_OLD_LABELS = dict(zip((*_GRADES[:3], *(f"Grade {i:2}" for i in range(1, 13))), _GRADES, strict=True))


@dataclass(frozen=True, slots=True)
class GradeCell:
    campus: str
    grade: str
    publisher_grade: str
    raw: str
    line: int
    count: int | None

    @property
    def status(self) -> ValueStatus:
        return ValueStatus.SUPPRESSED if self.count is None else ValueStatus.OBSERVED


@dataclass(frozen=True, slots=True)
class CampusGradeReport:
    year: int
    url: str
    downloaded_at: str
    sha256: str
    receipt: str | None
    cells: tuple[GradeCell, ...]


def _legacy(path: Path, year: int, raw: bytes) -> tuple[GradeCell, ...]:
    result = []
    for campus, place in _report(path, year, "campus", "grade", raw=raw).items():
        for label, (token, line) in place.cells.items():
            if label not in _OLD_LABELS:
                raise ContractError(f"Unknown PEIMS grade at line {line}")
            result.append(GradeCell(campus, _OLD_LABELS[label], label, token, line,
                                    None if token == _MASK else int(token)))
    return tuple(result)


def _modern(raw: bytes, year: int) -> tuple[GradeCell, ...]:
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.reader(stream, strict=True)
    period = f"{year - 1}-{year}"
    head = [next(reader, []) for _ in range(5)]
    if head[2] != [f"PEIMS Student Enrollment Data for {period}"] or tuple(head[4]) != _HEADER:
        raise ContractError(f"Unexpected PEIMS campus grade heading for {period}")
    seen = set()
    cells = []
    for row in reader:
        if not row:
            break
        line = reader.line_num
        if (len(row) != len(_HEADER) or row[0] != period or not re.fullmatch("[0-9]{9}", row[5])
                or row[5][:6] != row[3] or row[8] not in _GRADES):
            raise ContractError(f"Invalid PEIMS campus grade or identity at line {line}")
        campus, grade, token = row[5], row[8], row[9]
        if (campus, grade) in seen:
            raise ContractError(f"Duplicate PEIMS campus grade at line {line}")
        seen.add((campus, grade))
        if re.fullmatch("[0-9]+", token):
            count = int(token)
        elif re.fullmatch(r"<[1-9][0-9]{0,2}(?:,[0-9]{3})*", token):
            count = None
        else:
            raise ContractError(f"Unknown PEIMS grade count at line {line}")
        cells.append(GradeCell(campus, grade, grade, token, line, count))
    if not cells or [line for line in stream.read().splitlines() if line] != _NOTES:
        raise ContractError("Missing PEIMS grade rows or unexpected masking notes")
    return tuple(cells)


def screen_campus_grades(year: int, *, store: ProvenanceStore | None = None,
                         directory: Path | None = None) -> CampusGradeReport:
    """Read one pinned school year ending 2013–26. Omitted grades have no cell.

    For 2013 and 2014 use the retained October directory inputs folder.
    Later editions require their original acquisition store. This diagnostic
    never substitutes grades for school totals or for a missing profile.
    """
    if type(year) is not int or year not in range(2013, 2027):
        raise ContractError("Expected a school year ending in 2013 through 2026")
    root = files("teadata").joinpath("reference_cases")
    if year <= 2014:
        if directory is None or store is not None:
            raise ContractError("Supply only directory for the 2013 and 2014 grade files")
        name = f"campus-enrollment-{year}-grade.csv"
        entry = json.loads(root.joinpath("campus_october_enrollment.json").read_bytes())["inputs"][name]
        path = directory / name
        receipt = None
    else:
        if store is None or directory is not None:
            raise ContractError("Supply only store for campus grade editions from 2015")
        entry = json.loads(root.joinpath("campus_grades.json").read_bytes())[str(year)]
        receipt = entry["receipt"]
        record = store.read_record(receipt)
        if (record["kind"] != "acquisition" or record["method"] != "download"
                or record["resolved_year"] != year or record["dataset"] != "peims_student_enrollment_by_grade"
                or record["requested_url"] != entry["url"] or record["resolved_url"] != entry["url"]
                or record["downloaded_at"] != entry["downloaded_at"]
                or record["artifact"]["sha256"] != entry["sha256"]):
            raise ContractError(f"Wrong campus grade receipt for {year}")
        path = store.verify_artifact(entry["sha256"])
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != entry["sha256"]:
        raise ContractError(f"Wrong campus grade file for {year}")
    cells = _legacy(path, year, raw) if year <= 2018 else _modern(raw, year)
    if {c.grade for c in cells} != set(_GRADES):
        raise ContractError(f"Incomplete statewide grade inventory for {year}")
    return CampusGradeReport(year, entry["url"], entry["downloaded_at"], entry["sha256"], receipt, cells)
