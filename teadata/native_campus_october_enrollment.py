"""Qualify historical campus October enrollment from the Texas School Directory."""

import argparse
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
import re
from shutil import which
import subprocess
from typing import Any
from xml.etree import ElementTree

import pyarrow as pa

from .manifest import canonical_json, file_identity
from .native_geography_enrollment import Projection, _inputs, _require, prepare_projection_bundle, qualify_projection_bundle
from .native_historical_enrollment import DISTRICT_FIELD, _report
from .provenance import ProvenanceStore
from .release import DataRelease
from .values import ValueStatus

DATASET = "peims_campus_october_enrollment"
_YEARS = (2013, 2014)
# Directory row census and measurement-year PEIMS reconciliation for the pinned inputs.
_CENSUS = {
    2013: (9320, 8572, 818, 8, 8096, 99, 307, 70, 0),
    2014: (9345, 8590, 825, 8, 8143, 90, 286, 70, 1),
}


@dataclass(frozen=True, slots=True)
class _DirectoryCell:
    token: str
    page: int


def _directory_table(document: bytes, year: int) -> dict[str, _DirectoryCell]:
    pages = ElementTree.fromstring(document).findall(".//{*}page")
    _require(len(pages) == {2013: 200, 2014: 234}[year], "Unexpected Texas School Directory page count.")
    district = ""
    campuses = {}
    period = f"{year - 1}-{year % 100:02d}"
    for number, page in enumerate(pages, 1):
        # The pinned editions share these point ranges despite small row and page shifts.
        words = [(word.text or "", float(word.attrib["xMin"]), float(word.attrib["xMax"]),
                  float(word.attrib["yMin"])) for word in page.findall(".//{*}word")]
        labels = {token for token, x, _, y in words if 300 < x < 489 and y < 110}
        _require({period, "Cnty.-dist.", "Sch.", "enroll-"} <= labels,
                 f"Unexpected Texas School Directory header on PDF page {number}.")
        header = {y for token, x, _, y in words if token == "ment" and 470 < x < 477 and y < 130}
        _require(len(header) == 1, f"Ambiguous enrollment header on PDF page {number}.")
        bottom_of_header = next(iter(header))
        identifiers = sorted((word for word in words if word[3] > bottom_of_header and (
            303 < word[1] < 311 and re.fullmatch(r"[0-9]{3}-[0-9]{3}", word[0])
            or 332 < word[1] < 340 and re.fullmatch(r"[0-9]{3}", word[0])
        )), key=lambda word: word[3])
        enrollment = [(token, y) for token, x, right, y in words if 468 < x < 486 and 481 < right < 489]
        for identifier, x, _, y in identifiers:
            if x < 311:
                district = identifier.replace("-", "")
                continue
            values = [token for token, baseline in enrollment if abs(y - baseline) < 1]
            campus = district + identifier
            _require(bool(district) and campus not in campuses and len(values) == 1
                     and re.fullmatch(r"[0-9]+|–", values[0]) is not None,
                     f"Ambiguous campus enrollment for {campus} on PDF page {number}.")
            campuses[campus] = _DirectoryCell(values[0], number)
    return campuses


def _projection(paths: dict[str, Path], tool: str, year: int) -> Projection:
    directory_year = year + 1
    pdf = f"school_list-{directory_year}.pdf"
    notes = f"school_list_symbols_and_district_adds-{directory_year}.pdf"
    gender_file = f"campus-enrollment-{year}-gender.csv"
    grade_file = f"campus-enrollment-{year}-grade.csv"
    names = (pdf, notes, gender_file, grade_file, f"peims-about-{year}.html")
    document = subprocess.run([tool, "-bbox-layout", str(paths[pdf]), "-"], check=True, capture_output=True).stdout
    directory = _directory_table(document, year)
    gender = _report(paths[gender_file], year, "campus", "gender")
    grade = _report(paths[grade_file], year, "campus", "grade")
    _require(gender.keys() == grade.keys(), f"Archived PEIMS campus control rosters differ for {year}.")
    keys = sorted(gender)
    values: list[int | None] = []
    tokens: list[str | None] = []
    pages: list[int | None] = []
    statuses: list[str] = []
    reasons: list[str] = []
    for campus in keys:
        g = gender[campus]
        gr = grade[campus]
        _require((g.region, g.name, g.county) == (gr.region, gr.name, gr.county)
                 and g.cells.keys() <= {"Female", "Male"}, f"PEIMS campus identity or category differs for {campus}.")
        controls = {total for total in (g.total, gr.total) if total is not None}
        _require(len(controls) <= 1, f"Complete PEIMS campus controls disagree for {campus}, {year}.")
        cell = directory.get(campus)
        value = None
        if cell is None:
            status, reason = ValueStatus.MISSING, "absent_from_directory"
        elif cell.token == "–":
            status, reason = ValueStatus.SUPPRESSED, "publisher_mask"
        elif (count := int(cell.token)) in controls:
            value = count
            status, reason = ValueStatus.OBSERVED, "matches_complete_peims_partition"
        elif not controls:
            _require(count > 0, f"Unexpected uncorroborated directory zero for {campus}, {year}.")
            value = count
            status, reason = ValueStatus.OBSERVED, "peims_controls_masked"
        else:
            _require((year, campus, count, controls) == (2014, "015822002", 0, {282}),
                     f"Unexpected directory and PEIMS disagreement for {campus}, {year}.")
            status, reason = ValueStatus.INVALID, "conflicting_peims_controls"
        values.append(value)
        statuses.append(status.value)
        tokens.append(cell.token if cell else None)
        pages.append(cell.page if cell else None)
        reasons.append(reason)
    census = Counter(reasons)
    later_roster = directory.keys() - gender.keys()
    _require((len(directory), len(gender), len(later_roster),
              sum(directory[key].token != "0" for key in later_roster),
              *(census[reason] for reason in ("matches_complete_peims_partition", "peims_controls_masked",
                                             "publisher_mask", "absent_from_directory", "conflicting_peims_controls")))
             == _CENSUS[year], f"Historical campus October enrollment coverage changed for {year}.")
    table = pa.table({
        "campus_number": pa.array(keys, type=pa.string()),
        "publisher_campus_name": pa.array([gender[key].name for key in keys], type=pa.string()),
        DISTRICT_FIELD: pa.array(values, type=pa.int64()),
        DISTRICT_FIELD + "_status": pa.array(statuses, type=pa.string()),
        DISTRICT_FIELD + "_raw": pa.array(tokens, type=pa.string()),
        "publisher_pdf_page": pa.array(pages, type=pa.int64()),
        "enrollment_evidence": pa.array(reasons, type=pa.string()),
    })
    return Projection(DATASET, "campus", year, names, "campus_number",
        f"{year}–{directory_year % 100:02d} Texas School Directory, fall {year - 1} campus enrollment",
        "Public school students enrolled on the last Friday in October, including students outside membership. "
        "The following year's directory supplies the original count or mask. Campus IDs come from the measurement "
        "year's PEIMS roster. A missing directory entry, publisher mask or conflicting count has no numeric value.",
        table, DISTRICT_FIELD, "Enrollment", operation="read_directory_campus_october_enrollment")


def _registry() -> dict[str, Any]:
    return json.loads(files("teadata").joinpath("reference_cases/campus_october_enrollment.json").read_bytes())["inputs"]


def _projections(paths: dict[str, Path]) -> tuple[Projection, ...]:
    tool = which("pdftotext")
    _require(tool is not None, "Texas School Directory replay requires Poppler pdftotext.")
    assert tool is not None
    return tuple(_projection(paths, tool, year) for year in _YEARS)


def prepare_campus_october_enrollment(inputs: Path, output: Path) -> Path:
    registry = _registry()
    paths = _inputs(inputs, registry)
    return prepare_projection_bundle(paths, output, registry, _projections(paths), publisher_replay=True)


def qualify_campus_october_enrollment(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    registry = _registry()
    paths = {name: store.verify_artifact(source["sha256"]) for name, source in registry.items()}
    return qualify_projection_bundle(release, store, registry, _projections(paths), publisher_replay=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(canonical_json(file_identity(prepare_campus_october_enrollment(args.inputs, args.output))))


if __name__ == "__main__":
    main()
