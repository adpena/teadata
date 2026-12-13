"""Offline source screening for historical TAPR campus STUD enrollment.

These observations remain on HOLD for independent definition, denominator,
report and roster review. They never fill missing or masked PEIMS cells.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext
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
    if type(year) is not int or year not in range(2020, 2026):
        raise ContractError("Historical campus enrollment requires a 2020–2025 school year end")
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


def _descriptions(year: int, raw: bytes) -> dict[str, str]:
    if year <= 2023:
        entries = [(r[0], r[1], r[3]) for r in _Rows(raw.decode("cp1252")).rows if len(r) == 4]
    else:
        entries = [(e.code, e.publisher_type, e.publisher_description)
                   for e in extract_tapr_dictionary(raw, encoding="utf-8")]
    result = {}
    period = f"{year - 1}-{year % 100:02d}" if year in (2021, 2023) else str(year)
    for code, kind, label in entries:
        if code not in _CODES:
            continue
        unit = "count" if code.endswith("C") else "percent"
        if (code in result or kind != ("Numeric" if year <= 2023 else "Number")
                or not label or not label.startswith(f"Campus {period} ")
                or not label.lower().endswith(f" {unit}")):
            raise ContractError(f"Ambiguous or invalid TAPR {year} dictionary entry for {code}")
        result[code] = label
    if set(result) != set(_CODES):
        raise ContractError(f"Incomplete TAPR {year} campus enrollment dictionary")
    return result


def _cell(field: EnrollmentField, raw: str, line: int) -> EnrollmentCell:
    if field.unit == "count" and _COUNT.fullmatch(raw):
        return EnrollmentCell(field, raw, int(raw))
    if field.unit == "percent" and _PERCENT.fullmatch(raw):
        value = Decimal(raw)
        if value <= 100:
            return EnrollmentCell(field, raw, value)
    raise ContractError(f"Unexpected TAPR {field.code} token at line {line}: {raw!r}")


def _check_ratios(cells: tuple[EnrollmentCell, ...], line: int) -> None:
    # Test internal arithmetic only. Retain the original publisher percentages.
    values = {cell.field.code: cell.value for cell in cells}
    total = values["CPNTALLC"]
    if not total:
        raise ContractError(f"Zero TAPR enrollment denominator at line {line}")
    with localcontext() as context:
        context.prec = 28
        for code, percent in values.items():
            if not code.endswith("P"):
                continue
            count = values[code[:-1] + "C"]
            if count > total:
                raise ContractError(f"TAPR {code} count exceeds enrollment at line {line}")
            expected = (Decimal(count * 100) / total).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            if expected != percent:
                raise ContractError(f"Inconsistent TAPR {code} percentage at line {line}")


def _screen(source: EnrollmentSource, path: Path, dictionary: bytes) -> EnrollmentScreen:
    descriptions = _descriptions(source.year, dictionary)
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        labels = next(reader, []) if source.year >= 2024 else None
        header = next(reader, [])
        if (header[:1] != ["CAMPUS"] or len(set(header)) != len(header)
                or not set(_CODES).issubset(header) or (labels is not None and len(labels) != len(header))):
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
            cells = tuple(_cell(field, row[field.column - 1], line) for field in fields)
            _check_ratios(cells, line)
            rows.append(CampusEnrollment(key.removeprefix("'"), row[0], line, cells))
    if len(rows) != source.campuses:
        raise ContractError(f"Unexpected TAPR {source.year} campus count")
    return EnrollmentScreen(source, tuple(rows))


def screen_campus_enrollment(year: int, *, data: ProvenanceStore, dictionaries: ProvenanceStore) -> EnrollmentScreen:
    """Screen one school year ending in 2020–2025 using retained publisher downloads.

    Supply the CSV and dictionary provenance stores separately or pass the same
    store twice for consolidated evidence. Each campus row keeps the original
    line and one-based CSV columns in publisher order. All 17 tokens must be
    numeric. Unrecognized or suppressed tokens block the whole screen.

    Percentage agreement with the paired count and CPNTALLC at one decimal
    tests internal consistency only. It cannot establish the population,
    official denominator, or comparability to another series.
    """
    source = _source(year)
    path = _input(data, source.csv_receipt, year)
    dictionary = _input(dictionaries, source.dictionary_receipt, year)
    if (path.name, dictionary.name) != (source.csv_sha256, source.dictionary_sha256):
        raise ContractError(f"Unexpected TAPR {year} campus enrollment source revision")
    return _screen(source, path, dictionary.read_bytes())
