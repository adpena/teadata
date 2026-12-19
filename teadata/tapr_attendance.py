"""Typed annual attendance observations from reviewed TAPR downloads."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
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
    2019: 2021, 2020: 2021, 2021: 2023, 2022: 2023, 2025: 2026,
}
HISTORICAL_LEP_EDITIONS = frozenset({2015, 2017, 2019})
# Only the older single-header downloads use the historical transport and layout.
ARCHIVE_EDITIONS = frozenset({2015, 2017, 2019, 2021, 2023})
_REVIEWED_EDITIONS = ARCHIVE_EDITIONS | {2024, 2025, 2026}
_REVIEWED_EDITION_KEYS = frozenset(map(str, _REVIEWED_EDITIONS))
CHRONIC_ARCHIVE_EDITION_BY_YEAR = {2019: 2021, 2020: 2021, 2021: 2023, 2022: 2023, 2023: 2024, 2024: 2025, 2025: 2026}
_CHRONIC_SUFFIXES = {"N": "students_chronically_absent", "D": "eligible_students", "R": "percent"}
_COUNT = re.compile(r"[0-9]{1,11}(?:\.0)?")


def archival_download_selection(edition: int) -> str:
    return "PERF" if edition in {2015, 2017} else "GRAD"


def attendance_scopes(edition: int) -> tuple[str, ...]:
    # Named TPRS already covers the same measurement outside campuses.
    return ("campus",) if edition == 2026 else tuple(TAPR_SOURCE_KEYS)


def _populations(edition: int) -> dict[str, str]:
    return _POPULATIONS | {"T0": "gifted_talented"} if edition == 2026 else _POPULATIONS


def attendance_table_name(edition: int, year: int) -> str:
    base = "historical_attendance_rate"
    return f"{base}_{year}" if ARCHIVE_EDITION_BY_YEAR.get(year) == edition else base


def is_archive_attendance(edition: EditionKey) -> bool:
    return (edition.scope in TAPR_SOURCE_KEYS
            and edition.dataset == f"{edition.scope}_tapr_dropout_attendance"
            and any(edition.scope in attendance_scopes(report) and edition.edition == str(report)
                    and edition.table == attendance_table_name(report, year)
                    for year, report in ARCHIVE_EDITION_BY_YEAR.items()))


def chronic_archive_table(year: int) -> str:
    return f"historical_chronic_absence_{year}"


def chronic_archive_scopes(year: int) -> tuple[str, ...]:
    if type(year) is not int or year not in CHRONIC_ARCHIVE_EDITION_BY_YEAR:
        raise ContractError("Select a reviewed TAPR chronic absence measurement year")
    if year == 2025:
        return attendance_scopes(CHRONIC_ARCHIVE_EDITION_BY_YEAR[year])
    if year == 2024:
        # The named TPRS release already supplies Texas and ESC rates.
        return ("campus", "district")
    # Preserve the original cohort. The clean regional revision ships separately.
    return tuple(scope for scope in TAPR_SOURCE_KEYS if (year, scope) != (2023, "region"))


_ESC_2023_SHA = "2623a125254674870c14f5e9be35b0ff1b63922d76ad64a1cfca9bff19880798"
_ESC_2023_RECEIPT = "583f999250c6fd77db1d609a89e4bf5f85ac7dd6dffdfe4e60e8b0104da9fea1"


def _chronic_cohorts(year: int) -> tuple[tuple[str, ...], ...]:
    original = chronic_archive_scopes(year)
    return (original, ("region",)) if year == 2023 else (original,)


def _chronic_request(input_dir: Path, scope: str, year: int) -> TaprSourceRequest:
    if not any(scope in group for group in _chronic_cohorts(year)):
        raise ContractError("TAPR chronic absence scope has unresolved source evidence")
    request = _reviewed_request(input_dir, scope, edition=CHRONIC_ARCHIVE_EDITION_BY_YEAR[year])
    if (year, scope) != (2023, "region"):
        return request
    # TEA redelivered the identical two headers and 20 rows without the SAS
    # message. Read the complete replacement file, never trim a received file.
    mapping = request.mapping
    layout = mapping["layout"]
    if (mapping["input_sha256"] != "90633a53b2e7e2fdcd1af334f9602a45e81ad6b8181fd24b39ed1bc671b4342e"
            or layout != {"code_record": 2, "label_record": 1, "first_data_record": 3,
                          "last_data_record": 22, "annotations": [{
                              "kind": "footer", "first_record": 23, "last_record": 23,
                              "sha256": "76cc1ea0db298b4c2230783ea487a94c8979e1f3bdfeeb0ae53b536f1e087f91"}]}):
        raise ContractError("Unexpected predecessor for the regional TAPR chronic absence revision")
    return replace(request, mapping={**mapping, "input_sha256": _ESC_2023_SHA,
                                    "layout": {**layout, "annotations": []}})


def is_archive_chronic_absence(edition: EditionKey) -> bool:
    return (edition.dataset == f"{edition.scope}_tapr_dropout_attendance"
            and any(edition.edition == str(published) and edition.table == chronic_archive_table(year)
                    and any(edition.scope in group for group in _chronic_cohorts(year))
                    for year, published in CHRONIC_ARCHIVE_EDITION_BY_YEAR.items()))


def _parse_chronic(raw: tuple[str, str, str]) -> tuple[tuple[str, str, str], tuple[Decimal | None, Decimal | None, Decimal | None]]:
    numerator, denominator, rate_token = raw
    if raw in (_SUPPRESSED, _MISSING, _NO_MEMBERSHIP):
        status = {_SUPPRESSED: "suppressed", _MISSING: "missing", _NO_MEMBERSHIP: "not_applicable"}[raw]
        return (status, status, status), (None, None, None)
    if not _NUMERIC.fullmatch(rate_token) or not 0 <= (rate := Decimal(rate_token)) <= 100:
        raise ContractError("TAPR chronic absence rate has an unreviewed token or is outside 0–100")
    if (numerator, denominator) == ("-3", "-3"):
        return ("suppressed", "suppressed", "observed"), (None, None, rate)
    if not _COUNT.fullmatch(numerator) or not _COUNT.fullmatch(denominator):
        raise ContractError("TAPR chronic absence operands contain an unreviewed mixed-status tuple")
    absent, eligible = Decimal(numerator), Decimal(denominator)
    tenths = int(rate * 10)
    if not (0 <= absent <= eligible and eligible >= 5
            and (2 * tenths - 1) * eligible <= 2000 * absent < (2 * tenths + 1) * eligible):
        raise ContractError("TAPR chronic absence rate and its published operands disagree")
    return ("observed", "observed", "observed"), (absent, eligible, rate)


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
    if edition not in _REVIEWED_EDITIONS or scope not in attendance_scopes(edition):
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
    """Bind attendance fields to original codes, dictionary entries and physical columns."""
    if (scope not in TAPR_SOURCE_KEYS or request.edition not in _REVIEWED_EDITION_KEYS
            or request.dataset != f"{scope}_tapr_dropout_attendance"
            or request.key_field != TAPR_SOURCE_KEYS[scope]):
        raise ContractError("Select a reviewed TAPR attendance geography and report edition")
    edition = int(request.edition)
    if scope not in attendance_scopes(edition):
        raise ContractError("This TAPR edition has no reviewed attendance projection for that geography")
    resolved_year = _measurement_year(edition, measurement_year)
    code_only = edition in ARCHIVE_EDITIONS
    historical_lep = edition in HISTORICAL_LEP_EDITIONS
    columns = {field["code"]: field for field in request.mapping["fields"]}
    dictionary_scope = "Campus" if scope == "campus" else "District"
    selected = []
    for code, population in _populations(int(request.edition)).items():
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


def _chronic_fields(request: TaprSourceRequest, *, scope: str, year: int) -> tuple[dict, ...]:
    if (not any(scope in group for group in _chronic_cohorts(year))
            or ((year, scope) == (2023, "region") and request.mapping["input_sha256"] != _ESC_2023_SHA)
            or request.edition != str(CHRONIC_ARCHIVE_EDITION_BY_YEAR[year])
            or request.dataset != f"{scope}_tapr_dropout_attendance"
            or request.key_field != TAPR_SOURCE_KEYS[scope]):
        raise ContractError("TAPR chronic absence period or geography differs from the reviewed source")
    columns = {field["code"]: field for field in request.mapping["fields"]}
    legacy_header = int(request.edition) in ARCHIVE_EDITIONS
    selected = []
    for code, population in _populations(int(request.edition)).items():
        if code in {"M0", "F0"}:
            continue
        for suffix, measure in _CHRONIC_SUFFIXES.items():
            source_code = f"{scope[0].upper()}{code}CA{year % 100:02d}{suffix}"
            source = columns.get(source_code)
            if source is None:
                raise ContractError(f"TAPR chronic absence source is missing {source_code}")
            if (legacy_header and source["code"] != source["label"]
                    or not legacy_header and "Chronic Absenteeism" not in source["label"]):
                raise ContractError(f"TAPR chronic absence header differs for {source_code}")
            selected.append({**source, "field": f"chronic_absence_{population}_{measure}",
                             "publisher_field": source["field"], "population": population, "measure": measure})
    return tuple(selected)


def attendance_batches(
    input_dir: Path, *, scope: str, edition: int = 2025, measurement_year: int | None = None,
) -> Iterator[pa.RecordBatch]:
    """Stream typed values, original tokens, statuses and CSV record numbers.

    The underlying reader verifies the source hash, declared headers and keys
    at EOF. A producer must exhaust this iterator before admitting an output.
    """
    request = _reviewed_request(input_dir, scope, edition=edition)
    fields = _attendance_fields(request, scope=scope, measurement_year=measurement_year)
    yield from _projection_batches(request, fields, scope=scope, chronic=False)


def chronic_absence_batches(input_dir: Path, *, scope: str, year: int) -> Iterator[pa.RecordBatch]:
    """Stream the reviewed TAPR chronic absence fields and separate disclosure status by field."""
    request = _chronic_request(input_dir, scope, year)
    fields = _chronic_fields(request, scope=scope, year=year)
    yield from _projection_batches(request, fields, scope=scope, chronic=True)


def _projection_batches(request: TaprSourceRequest, fields: tuple[dict, ...], *, scope: str,
                        chronic: bool) -> Iterator[pa.RecordBatch]:
    import pyarrow as pa
    import pyarrow.compute as pc

    code_only = int(request.edition) in ARCHIVE_EDITIONS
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
                        if chronic:
                            statuses, values = _parse_chronic(raw)
                        else:
                            status, values = _parse(raw, legacy_grad=code_only)
                            statuses = (status, status, status)
                        rows.append((statuses, values))
                    except ContractError as error:
                        raise ContractError(f"{request.dataset} record {record}, {group[0]['population']}: {error}") from error
                for column, (field, raw_array) in enumerate(zip(group, raw_columns, strict=True)):
                    name = field["field"]
                    precision = 4 if field["measure"] == "percent" else 12
                    scale = 0 if chronic and field["measure"] != "percent" else 1
                    arrays[name] = pa.array([values[column] for _, values in rows], type=pa.decimal128(precision, scale))
                    arrays[f"attendance_raw_{name}"] = raw_array
                    arrays[f"attendance_status_{name}"] = pa.array([status[column] for status, _ in rows], type=pa.string())
            yield pa.RecordBatch.from_pydict(arrays)
            first_record += batch.num_rows
        if first_record - request.mapping["layout"]["first_data_record"] != reader.summary.rows:
            raise ContractError("TAPR attendance projection lost source rows")
