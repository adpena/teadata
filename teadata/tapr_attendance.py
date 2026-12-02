"""Typed annual attendance observations from reviewed TAPR downloads."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
import re
from typing import TYPE_CHECKING

from .manifest import ContractError
from .tapr import TAPR_SOURCE_KEYS, TaprSourceRequest, tapr_source_identifiers
from .teadata_config import load_config

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from .dataset_metadata import EditionKey

MEASUREMENT_YEAR = 2024
_POPULATIONS = {
    "A0": "all_students", "B0": "african_american", "H0": "hispanic", "W0": "white",
    "I0": "american_indian", "30": "asian", "40": "pacific_islander", "20": "two_or_more_races",
    "M0": "male", "F0": "female", "S0": "special_education", "E0": "economically_disadvantaged",
    "L0": "eb_el", "R0": "at_risk",
}
_SUFFIXES = {"N": "days_present", "D": "days_membership", "R": "percent"}
_DICTIONARY_MEASURES = {"N": "Days Present", "D": "Days Membership", "R": "Rate"}
_NUMERIC = re.compile(r"[0-9]{1,11}(?:\.[0-9])?")
_SUPPRESSED = ("-1",) * 3
_MISSING = ("",) * 3
_NO_MEMBERSHIP = (".",) * 3
ARCHIVE_EDITION_BY_YEAR = {
    2013: 2015, 2014: 2015, 2015: 2017, 2016: 2017, 2017: 2019, 2018: 2019,
    2019: 2021, 2020: 2021, 2021: 2023, 2022: 2023,
}
HISTORICAL_LEP_EDITIONS = frozenset({2015, 2017, 2019})
ARCHIVE_EDITIONS = frozenset(ARCHIVE_EDITION_BY_YEAR.values())
_REVIEWED_EDITIONS = ARCHIVE_EDITIONS | {2024, 2025}
_REVIEWED_EDITION_KEYS = frozenset(map(str, _REVIEWED_EDITIONS))


def archival_download_selection(edition: int) -> str:
    return "PERF" if edition in {2015, 2017} else "GRAD"


def attendance_table_name(edition: int, year: int) -> str:
    base = "historical_attendance_rate"
    return f"{base}_{year}" if edition in ARCHIVE_EDITIONS else base


def is_archive_attendance(edition: EditionKey) -> bool:
    return (edition.scope in TAPR_SOURCE_KEYS
            and edition.dataset == f"{edition.scope}_tapr_dropout_attendance"
            and any(edition.edition == str(report) and edition.table == attendance_table_name(report, year)
                    for year, report in ARCHIVE_EDITION_BY_YEAR.items()))


def _parse(raw: tuple[str, str, str], *, legacy_grad: bool = False) -> tuple[str, tuple[Decimal | None, Decimal | None, Decimal | None]]:
    if raw == _SUPPRESSED:
        return "suppressed", (None, None, None)
    if raw == _MISSING:
        return "missing", (None, None, None)
    if legacy_grad and raw == _NO_MEMBERSHIP:
        return "not_applicable", (None, None, None)
    if not all(_NUMERIC.fullmatch(token) for token in raw):
        raise ContractError("TAPR attendance contains an unreviewed or mixed-status tuple")
    present, membership, rate = map(Decimal, raw)
    if not (900 <= membership and 0 <= present <= membership and 0 <= rate <= 100):
        raise ContractError("TAPR attendance numeric tuple is outside its reviewed range")
    # Scale the comparison to integer tenths. Keep the publisher rate including
    # its original token, and compare the exact half-up rounding interval.
    def tenths(token: str) -> int:
        whole, _, fraction = token.partition(".")
        return 10 * int(whole) + int(fraction or "0")

    p, m, r = map(tenths, raw)
    if not (2 * r - 1) * m <= 2000 * p < (2 * r + 1) * m:
        raise ContractError("TAPR published attendance rate differs from its source operands")
    return "observed", (present, membership, rate)


def _reviewed_request(input_dir: Path, scope: str, *, edition: int = 2025) -> TaprSourceRequest:
    if scope not in TAPR_SOURCE_KEYS or edition not in _REVIEWED_EDITIONS:
        raise ContractError("Select a reviewed TAPR attendance geography and report edition")
    request, = load_config().tapr_source_requests(f"{scope}_tapr_dropout_attendance", edition, input_dir=input_dir)
    return request


def _measurement_year(edition: int, year: int | None) -> int:
    if edition not in _REVIEWED_EDITIONS:
        raise ContractError("Select a reviewed TAPR attendance report edition")
    if edition in ARCHIVE_EDITIONS:
        if type(year) is not int or ARCHIVE_EDITION_BY_YEAR.get(year) != edition:
            selection = archival_download_selection(edition)
            raise ContractError(f"Publisher edition {edition} requires attendance measurement year from its reviewed {selection} file")
        return year
    if year is not None and (type(year) is not int or year != edition - 1):
        raise ContractError("TAPR attendance measurement year differs from the reviewed edition")
    return edition - 1


def _attendance_fields(
    request: TaprSourceRequest, *, scope: str, measurement_year: int | None = None,
) -> tuple[dict, ...]:
    """Bind 42 fields to original codes, dictionary entries and physical columns."""
    if (scope not in TAPR_SOURCE_KEYS or request.edition not in _REVIEWED_EDITION_KEYS
            or request.dataset != f"{scope}_tapr_dropout_attendance"
            or request.key_field != TAPR_SOURCE_KEYS[scope]):
        raise ContractError("Select a reviewed TAPR attendance geography and report edition")
    edition = int(request.edition)
    resolved_year = _measurement_year(edition, measurement_year)
    code_only = edition in ARCHIVE_EDITIONS
    historical_lep = edition in HISTORICAL_LEP_EDITIONS
    columns = {field["code"]: field for field in request.mapping["fields"]}
    dictionary_scope = "Campus" if scope == "campus" else "District"
    selected = []
    for code, population in _POPULATIONS.items():
        if code == "L0" and historical_lep:
            population = "lep"
        for suffix, measure in _SUFFIXES.items():
            source_code = f"{scope[0].upper()}{code}AT{resolved_year % 100:02d}{suffix}"
            source = columns.get(source_code)
            if (source is None or (code_only and source["label"] != source_code)
                    or (not code_only and (
                        not source["label"].startswith(f"{scope.title()} {resolved_year} Attendance:")
                        or (suffix == "D" and not source["label"].endswith("Days Membership"))))):
                raise ContractError(f"TAPR attendance contract is missing the reviewed field {source_code}")
            if edition == 2021 or historical_lep:
                description = source.get("publisher_description") or ""
                if (source.get("dictionary_status") != "documented" or source.get("publisher_type") != "Numeric"
                        or not description.startswith(f"{dictionary_scope} {resolved_year} Attendance: ")
                        or not description.endswith(_DICTIONARY_MEASURES[suffix])
                        or (historical_lep and (source.get("publisher_length") != "8"
                            or (code == "L0" and description !=
                                f"{dictionary_scope} {resolved_year} Attendance: LEP {_DICTIONARY_MEASURES[suffix]}")))):
                    raise ContractError(f"TAPR attendance dictionary differs for {source_code}")
            selected.append({**source, "field": f"attendance_{population}_{measure}",
                             "publisher_field": source["field"], "population": population, "measure": measure})
    return tuple(selected)


def attendance_batches(
    input_dir: Path, *, scope: str, edition: int = 2025, measurement_year: int | None = None,
) -> Iterator[pa.RecordBatch]:
    """Stream typed values, original tokens, statuses and CSV record numbers.

    The underlying reader verifies the source hash, declared headers and keys
    at EOF. A producer must exhaust this iterator before admitting an output.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    request = _reviewed_request(input_dir, scope, edition=edition)
    fields = _attendance_fields(request, scope=scope, measurement_year=measurement_year)
    code_only = edition in ARCHIVE_EDITIONS
    key = request.key_field
    layout = request.mapping["layout"]
    first_record = layout["first_data_record"]
    # The source reader checks the exact hash of every declared annotation.
    # A footer after the data never shifts the physical source-row numbers.
    if any(note["kind"] != "footer" or note["first_record"] <= layout["last_data_record"]
           for note in layout["annotations"]):
        raise ContractError("TAPR attendance requires contiguous data records and only reviewed trailing notes")
    with request.open() as reader:
        for batch in reader:
            arrays = {}
            if key is not None:
                raw_keys = batch.column(key)
                canonical = tapr_source_identifiers(raw_keys, key_field=key, dataset=request.dataset, edition=request.edition)
                arrays[key] = (pc.call_function("utf8_slice_codeunits", [canonical], options=pc.SliceOptions(start=1))
                               if scope in {"district", "campus"} else canonical)
                arrays[f"attendance_raw_{key}"] = raw_keys
            arrays["attendance_source_record"] = pa.array(range(first_record, first_record + batch.num_rows), type=pa.int64())
            for offset in range(0, len(fields), 3):
                group = fields[offset:offset + 3]
                raw_columns = [batch.column(field["publisher_field"]) for field in group]
                tokens = zip(*(column.to_pylist() for column in raw_columns), strict=True)
                rows = []
                for record, raw in enumerate(tokens, first_record):
                    try:
                        rows.append(_parse(raw, legacy_grad=code_only))
                    except ContractError as error:
                        raise ContractError(f"{request.dataset} record {record}, {group[0]['population']}: {error}") from error
                statuses = pa.array([status for status, _ in rows], type=pa.string())
                for column, (field, raw_array) in enumerate(zip(group, raw_columns, strict=True)):
                    name = field["field"]
                    precision = 4 if field["measure"] == "percent" else 12
                    arrays[name] = pa.array([values[column] for _, values in rows], type=pa.decimal128(precision, 1))
                    arrays[f"attendance_raw_{name}"] = raw_array
                    arrays[f"attendance_status_{name}"] = statuses
            yield pa.RecordBatch.from_pydict(arrays)
            first_record += batch.num_rows
        if first_record - request.mapping["layout"]["first_data_record"] != reader.summary.rows:
            raise ContractError("TAPR attendance projection lost source rows")
