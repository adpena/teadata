"""Offline source screening for historical TAPR campus STUD enrollment.

These observations remain on HOLD for independent definition, denominator,
report and roster review. They never fill missing or masked PEIMS cells.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from .identifiers import canonical_source_identifier
from .manifest import ContractError
from .native_tapr_membership_history import _COUNT, _PERCENT, _campus_history, _input
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .tapr_dictionary import extract_tapr_dictionary
from .teadata_config import load_config

_CODES = ("CPNTALLC", *(f"CPNT{group}{unit}" for group in
                       ("RSK", "DSL", "FOS", "GIF", "HOM", "MLC", "504", "TT1") for unit in "CP"))

def _inventory(year: int) -> frozenset[str]:
    """All CPNT fields in each pinned STUD edition, including unpaired denominators."""
    groups = ("GEE GPK GKN G01 G02 G03 G04 G05 G06 G07 G08 G09 G10 G11 G12 "
              "BLA HIS WHI IND ASI PCI TWO FEM MAL ECO NED LEP IMM MIG BIL SPE").split()
    groups.extend(["ALL"] if year <= 2023 else ["GP3", "GP4"])
    codes = set(_CODES)
    codes.update(f"CPNT{group}{unit}" for group in groups for unit in "CP")
    if year == 2020:
        codes.update(("CPNTG9XC", "CPNTVHSC", "CPNTVHSP"))
    return frozenset(codes)


# Earlier STUD dictionaries are retained separately from the CSV acquisitions.
_LEGACY_DICTIONARIES = {
    2020: ("9707d77fa072f836982839ba313409cdf5f8c54c907f91c9c112a8ac9af89161",
           "94c8d7930898a3b75e3612a4c47f5016bebf879135df2a2e70461b878a58ea9b"),
    2021: ("ba2092fe329d12c6c1daf677d5fb50e8d8fc4cceec0190548fd57c9c889497da",
           "86581da6d6b4f806b791d7c29645252789ba7a40855e4390abb51de4c17036b7"),
    2022: ("bee63cc952e0af915a811feac3f526d3fcd8ab55eb1036c9bd2a0d9c6523d892",
           "043a9d60725dd2f5dc378206ce113925d98809944f79a603f6156dcc4848f060"),
    2023: ("cf6171cfee576a0842b6118b261134e7c3d1b9533248daba11dbe8ca11181396",
           "a7e397d5186a05c3b3176c1785c91962f798ad5f28ddc5bc7c304693b3346d6d"),
}


@dataclass(frozen=True, slots=True)
class EnrollmentSource:
    year: int
    csv_receipt: str
    csv_sha256: str
    dictionary_receipt: str
    dictionary_sha256: str
    campuses: int


def _source(year: int) -> EnrollmentSource:
    if type(year) is not int or year not in range(2020, 2027):
        raise ContractError("Historical campus enrollment requires a 2020–2026 school year end")
    if year == 2026:
        # The December STUD bulk response supersedes the failed November download.
        return EnrollmentSource(
            year,
            "f1696d436cf07feb6ac05377e073c04a49a1a1d2fd9f7ad012baf90d0e30e808",
            "9d31fcaf5b8453f977f177e0f05f592fa0595852920d804cdc326905e2533a79",
            "22f8efe6665963c7f349233c0f2af63f7485399be10acc72217c37018fd4d981",
            "343a1128b31a9e52f853d2cd0c72db7d37a78da9c392436396f71ccf4a980bd7",
            9105,
        )
    if year in _LEGACY_DICTIONARIES:
        source = next(s for s in _campus_history() if s.selection.year == year)
        return EnrollmentSource(year, source.selection.acquisition, source.raw_sha256,
                                *_LEGACY_DICTIONARIES[year], source.selection.row_count)
    # The later membership downloads are different artifacts, even in the same year.
    profile = load_config().resolve_dataset("campus_tapr_student_profile", year, exact=True)
    refs = {ref.reference_id: ref for ref in profile.metadata.references}

    def identity(key: str) -> tuple[str, str]:
        ref = refs[key]
        if len(ref.provenance_ids) != 1 or not ref.reviewed_sha256:
            raise ContractError(f"Missing unique TAPR {year} {key} source identity")
        return ref.provenance_ids[0], ref.reviewed_sha256

    return EnrollmentSource(year, *identity("csv_headers"),
                            *identity("dictionary" if year == 2024 else "actual2025_dictionary"),
                            9082 if year == 2024 else 9084)


@dataclass(frozen=True, slots=True)
class EnrollmentField:
    code: str
    column: int
    description: str
    csv_label: str | None
    unit: Literal["count", "percent"]


@dataclass(frozen=True, slots=True)
class EnrollmentCell:
    field: EnrollmentField
    raw: str
    value: int | Decimal


@dataclass(frozen=True, slots=True)
class CampusEnrollment:
    campus: str
    raw_campus: str
    line: int
    cells: tuple[EnrollmentCell, ...]


@dataclass(frozen=True, slots=True)
class EnrollmentScreen:
    source: EnrollmentSource
    rows: tuple[CampusEnrollment, ...]


@dataclass(frozen=True, slots=True)
class EnrollmentAudit:
    source: EnrollmentSource
    fields: tuple[EnrollmentField, ...]
    numeric_cells: int
    vhs_missing_dots: int


def _descriptions(year: int, raw: bytes, codes: frozenset[str]) -> dict[str, str]:
    if year <= 2023:
        entries = [(r[0], r[1], r[3]) for r in _Rows(raw.decode("cp1252")).rows if len(r) == 4]
    else:
        entries = [(e.code, e.publisher_type, e.publisher_description)
                   for e in extract_tapr_dictionary(raw, encoding="utf-8")]
    result = {}
    period = f"{year - 1}-{year % 100:02d}" if year in (2021, 2023) else str(year)
    for code, kind, label in entries:
        if code not in codes:
            continue
        unit = "count" if code.endswith("C") else "percent"
        if (code in result or kind != ("Numeric" if year <= 2023 else "Number")
                or not label or not label.startswith(f"Campus {period} ")
                or not label.lower().endswith(f" {unit}")):
            raise ContractError(f"Ambiguous or invalid TAPR {year} dictionary entry for {code}")
        result[code] = label
    if result.keys() != codes:
        raise ContractError(f"Incomplete TAPR {year} campus enrollment dictionary")
    for code, label in result.items():
        if code.endswith("P") and (label.casefold().rsplit(" ", 1)[0] !=
                                   result[code[:-1] + "C"].casefold().rsplit(" ", 1)[0]):
            raise ContractError(f"Mismatched TAPR {year} dictionary pair for {code}")
    return result


def _cell(field: EnrollmentField, raw: str, line: int) -> EnrollmentCell:
    if field.unit == "count" and _COUNT.fullmatch(raw):
        return EnrollmentCell(field, raw, int(raw))
    if field.unit == "percent" and _PERCENT.fullmatch(raw):
        value = Decimal(raw)
        if value <= 100:
            return EnrollmentCell(field, raw, value)
    raise ContractError(f"Unexpected TAPR {field.code} token at line {line}: {raw!r}")


def _tenths(value: int | Decimal) -> int:
    numerator, denominator = value.as_integer_ratio()
    return numerator * 10 // denominator


def _check_ratios(cells: tuple[EnrollmentCell, ...], line: int) -> None:
    # Test internal arithmetic only. Retain the original publisher percentages.
    values = {cell.field.code: cell.value for cell in cells}
    total = values["CPNTALLC"]
    if not total:
        raise ContractError(f"Zero TAPR enrollment denominator at line {line}")
    if "CPNTG9XC" in values:
        grades = values["CPNTG9XC"]
        if grades > total or grades != sum(values[f"CPNTG{i:02}C"] for i in range(9, 13)):
            raise ContractError(f"Inconsistent TAPR grades 9–12 at line {line}")
        if not grades and (values["CPNTVHSC"] or "CPNTVHSP" in values):
            raise ContractError(f"Expected zero CPNTVHSC and missing CPNTVHSP at line {line}")
    for code, percent in values.items():
        if not code.endswith("P"):
            continue
        count = values[code[:-1] + "C"]
        denominator = values["CPNTG9XC"] if code == "CPNTVHSP" else total
        if count > denominator:
            raise ContractError(f"TAPR {code} count exceeds enrollment at line {line}")
        # Half-up in integer tenths of a percent, independent of decimal context.
        if (int(count) * 2000 + int(denominator)) // (2 * int(denominator)) != _tenths(percent):
            raise ContractError(f"Inconsistent TAPR {code} percentage at line {line}")
    if "CPNTG9XC" in values and values["CPNTG9XC"] and "CPNTVHSP" not in values:
        raise ContractError(f"Unexpected missing CPNTVHSP at line {line}")


def _rows(source: EnrollmentSource, path: Path, dictionary: bytes, *,
          complete: bool) -> Iterator[tuple[tuple[EnrollmentField, ...], CampusEnrollment]]:
    codes = _inventory(source.year) if complete else frozenset(_CODES)
    descriptions = _descriptions(source.year, dictionary, codes)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        labels = next(reader, []) if source.year >= 2024 else None
        header = next(reader, [])
        if (header[:1] != ["CAMPUS"] or len(set(header)) != len(header)
                or (complete and {c for c in header if c.startswith("CPNT")} != codes)
                or not codes.issubset(header) or (labels is not None and len(labels) != len(header))):
            raise ContractError("Invalid TAPR campus enrollment header")
        fields = tuple(EnrollmentField(code, i + 1, descriptions[code], labels[i] if labels else None,
                                       "count" if code.endswith("C") else "percent")
                       for i, code in enumerate(header) if code in descriptions)
        for row in reader:
            line = reader.line_num
            if len(row) != len(header):
                raise ContractError(f"Incomplete TAPR campus enrollment row at line {line}")
            key = canonical_source_identifier(row[0], width=9)
            if key is None or key in seen:
                raise ContractError(f"Missing or duplicate TAPR campus at line {line}")
            seen.add(key)
            cells = tuple(_cell(field, row[field.column - 1], line) for field in fields
                          if not (field.code == "CPNTVHSP" and row[field.column - 1] == "."))
            _check_ratios(cells, line)
            yield fields, CampusEnrollment(key.removeprefix("'"), row[0], line, cells)
    if len(seen) != source.campuses:
        raise ContractError(f"Unexpected TAPR {source.year} campus count")


def _screen(source: EnrollmentSource, path: Path, dictionary: bytes) -> EnrollmentScreen:
    return EnrollmentScreen(source, tuple(row for _, row in _rows(source, path, dictionary, complete=False)))


def screen_campus_enrollment(year: int, *, data: ProvenanceStore, dictionaries: ProvenanceStore) -> EnrollmentScreen:
    """Screen one school year ending in 2020–2026 using retained publisher downloads.

    Supply the CSV and dictionary provenance stores separately or pass the same
    store twice for consolidated evidence. Each campus row keeps the original
    line and one-based CSV columns in publisher order. All 17 tokens must be
    numeric. Unrecognized or suppressed tokens block the whole screen.

    Percentage agreement with the paired count and CPNTALLC at one decimal
    tests internal consistency only. It cannot establish the population,
    official denominator, or comparability to another series.
    """
    return _screen(*_inputs(year, data, dictionaries))


def _inputs(year: int, data: ProvenanceStore, dictionaries: ProvenanceStore) -> tuple[EnrollmentSource, Path, bytes]:
    source = _source(year)
    path = _input(data, source.csv_receipt, year)
    dictionary = _input(dictionaries, source.dictionary_receipt, year)
    if (path.name, dictionary.name) != (source.csv_sha256, source.dictionary_sha256):
        raise ContractError(f"Unexpected TAPR {year} campus enrollment source revision")
    return source, path, dictionary.read_bytes()


def audit_campus_enrollment(year: int, *, data: ProvenanceStore, dictionaries: ProvenanceStore) -> EnrollmentAudit:
    """Check every historical CPNT pair in one pass without retaining campus rows.

    The 2019–20 grades 9–12 career education percentage uses CPNTG9XC.
    Count its literal dots separately. Return only after full roster validation.
    This offline diagnostic confers no release or cross-series approval.
    """
    source, path, dictionary = _inputs(year, data, dictionaries)
    numeric = dots = 0
    fields: tuple[EnrollmentField, ...] = ()
    for fields, row in _rows(source, path, dictionary, complete=True):
        numeric += len(row.cells)
        dots += len(fields) - len(row.cells)
    return EnrollmentAudit(source, fields, numeric, dots)
