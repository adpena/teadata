"""Offline revision checks for retained TPRS campus reports. No release or fetch."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from .attendance_chronic import (
    AttendanceIdentityError, AttendanceReportUnavailable, _percent, _read_attendance_report, definition,
)
from .column_schema import _unique_object
from .current_tprs_attendance import _DECEMBER_19_INTAKE
from .manifest import ContractError
from .named_district_attendance import _CONTROLS, _publisher
from .provenance import ProvenanceStore

_ROSTER = "e395e4f86c1cf58935d8e7d74b1eed49cd6e06c114d5d9c5fef9981445c2701e"
_BROKER_ERROR = "ebda8ec872de0a63190eed2bafaa7ed1e611114858c3f5b60d01e0f8e02458ce"


def _journal(outcomes: Path, roster: set[str]) -> tuple[str, dict[str, str | None]]:
    """Take the current selection only. Superseded attempts stay in the store."""
    if not outcomes.is_dir():
        raise ContractError("Missing campus outcomes directory")
    digest = sha256()
    selected: dict[str, str | None] = {}
    # A failed directory scan must never look like an empty queue.
    for path in sorted(outcomes.iterdir()):
        if not path.name.startswith("2026-") or path.suffix != ".json":
            continue
        raw = path.read_bytes()
        result = json.loads(raw, object_pairs_hook=_unique_object)
        campus = result["campus"]
        receipt = result["receipt"]
        if (campus not in roster or campus in selected or path.name != f"2026-{campus}.json"
                or result["roster_sha256"] != _ROSTER or result["edition"] != "2026"
                or (receipt is None and result["status"] != "transport_hold")):
            raise ContractError("Campus outcome does not match its roster, report edition or identity")
        digest.update(sha256(raw).digest())
        selected[campus] = receipt
    return digest.hexdigest(), selected


def _controls(identifier: str, level: str) -> dict[str, str]:
    controls = {**_CONTROLS, "_program": "perfrept.perfmast.sas", "lev": level,
                "id": identifier, "prgopt": "reports/tapr/attendgrad.sas"}
    if level == "C":
        controls["dds_report"] = "D3"
    return controls


def _body(store: ProvenanceStore, receipt: str, identifier: str, level: str) -> bytes:
    return _publisher(store, receipt, _controls(identifier, level))


def _compare(token: str, expected: str | None, grid: dict[str, Any]) -> str:
    if expected is None:
        return "no_reference"
    _, status = _percent(token, grid)
    _, direct_status = _percent(expected, grid)
    if status != "observed" or direct_status != "observed":
        return "undisclosed"
    return "equal" if token == expected else "different"


@dataclass(frozen=True)
class _Reference:
    tokens: dict[tuple[int, str], str]
    issue: dict[str, Any] | None = None


@dataclass(frozen=True)
class _Evidence:
    roster: set[str]
    campuses: ProvenanceStore
    grid: dict[str, Any]
    reference: Callable[[str], _Reference]


def _evidence(store: ProvenanceStore, intake: Path, intake_sha256: str, journal: Path) -> _Evidence:
    raw = intake.read_bytes()
    if sha256(raw).hexdigest() != intake_sha256 or intake_sha256 != _DECEMBER_19_INTAKE:
        raise ContractError("Use the reviewed December 19 direct attendance intake")
    direct = json.loads(raw)
    raw = (journal / "rosters.json").read_bytes()
    if sha256(raw).hexdigest() != _ROSTER:
        raise ContractError("Campus attendance roster differs from the reviewed selection")
    roster = set(json.loads(raw)["2026"])
    grid = definition("2026")
    campus_store = ProvenanceStore(journal / "provenance")

    @cache
    def reference(identifier: str) -> _Reference:
        state = identifier == "S"
        receipt = direct["direct"]["S"] if state else direct["districts"].get(identifier)
        if receipt is None:
            return _Reference({}, {"status": "missing_receipt"})
        body = _body(store, receipt, identifier, "S" if state else "D")
        try:
            rows = _read_attendance_report(body, scope="state" if state else "district", identifier=identifier,
                                           url=store.read_record(receipt)["requested_url"], edition="2026", grid=grid)
        except AttendanceReportUnavailable as error:
            if identifier != "111801":
                raise
            return _Reference({}, {"status": "publisher_notice", "receipt": receipt, "notice": error.notice})
        tokens = {}
        controls = {}
        for year in grid["measurement_years"]:
            for measure in grid["sections"].values():
                field = f"{measure}_all_students_percent"
                token = rows[year][f"attendance_raw_{field}"]
                tokens[year, measure] = token
                status = rows[year][f"attendance_status_{field}"]
                if status != "observed":
                    controls[f"{year}/{measure}"] = {"token": token, "status": status}
        issue = {"status": "undisclosed", "receipt": receipt, "controls": controls} if controls else None
        return _Reference(tokens, issue)

    return _Evidence(roster, campus_store, grid, reference)


class _CampusControls:
    """Check only the shared measurement year. Keep newer TPRS cells out of the comparison."""

    def __init__(self, root: Path, evidence: _Evidence):
        import pyarrow as pa

        from . import tapr_attendance as tapr

        request = tapr._reviewed_request(root, "campus", edition=2026)
        self.digest = request.mapping["input_sha256"]
        self.cohorts: dict[str, dict[str, Any]] = {}
        self.fields: dict[str, tuple[str, str, str]] = {}
        self.positions: dict[str, int] = {}
        self.columns: dict[str, pa.ChunkedArray] = {}
        for measure, definitions, batches in (
            ("attendance", tapr._attendance_fields(request, scope="campus", measurement_year=2025),
             tapr.attendance_batches(root, scope="campus", edition=2026, measurement_year=2025)),
            ("chronic_absence", tapr._chronic_fields(request, scope="campus", year=2025),
             tapr.chronic_absence_batches(root, scope="campus", year=2025)),
        ):
            names = ["campus_number", "attendance_source_record"]
            by_population = {f["population"]: f for f in definitions if f["measure"] == "percent"}
            for group in evidence.grid["populations"]:
                rate = by_population[group]
                field = f"{measure}_{group}_percent"
                num, den, pct = (f["field"] for f in definitions if f["population"] == group)
                if pct != field or rate["field"] != field:
                    raise ContractError("Unexpected TAPR campus rate binding")
                self.fields[field] = rate["code"], num, den
                names.extend((field, "attendance_raw_" + field, "attendance_status_" + field,
                              "attendance_status_" + num, "attendance_status_" + den))

            # Both scans verify their full input at EOF. Only keep the overlapping columns.
            parts = [batch.select(names) for batch in batches]
            if not parts:
                raise ContractError("Empty TAPR campus roster")
            table = pa.Table.from_batches(parts)
            positions = {key: row for row, key in enumerate(table["campus_number"].to_pylist())}
            if len(positions) != table.num_rows or positions.keys() != evidence.roster:
                raise ContractError("TAPR campus roster differs from the reviewed TPRS roster")
            if self.positions and (positions != self.positions or not table["attendance_source_record"].equals(
                    self.columns["attendance_source_record"])):
                raise ContractError("TAPR measures have different source records")
            self.positions = positions
            self.columns.update({name: table[name] for name in names[1:]})
        if len(self.fields) != 24:
            raise ContractError("Expected twelve campus populations for each attendance measure")

    def observe(self, campus: str, rows: dict[int, dict[str, Any]], item: dict[str, Any]) -> None:
        status_key = item["status"]
        if status_key not in self.cohorts:
            self.cohorts[status_key] = {
                "campuses": 0, "totals": Counter(),
                "current_statuses": {field: Counter() for field in self.fields},
                "prior": {field: {"comparisons": Counter(), "tprs_tapr_statuses": Counter(),
                                   "tapr_operand_statuses": Counter()} for field in self.fields},
            }
        cohort = self.cohorts[status_key]
        cohort["campuses"] += 1
        prior, current = rows[2025], rows[2026]
        i = self.positions[campus]
        for field, (code, num, den) in self.fields.items():
            status = "attendance_status_" + field
            cohort["current_statuses"][field][current[status]] += 1
            counts = cohort["prior"][field]
            left, right = prior[status], self.columns[status][i].as_py()
            operands = [self.columns["attendance_status_" + key][i].as_py() for key in (num, den)]
            counts["tprs_tapr_statuses"][f"{left}/{right}"] += 1
            counts["tapr_operand_statuses"]["/".join(operands)] += 1
            result = "incomplete"
            if left == right == "observed":
                result = "equal" if prior[field] == self.columns[field][i].as_py() else "different"
            counts["comparisons"][result] += 1
            cohort["totals"][result] += 1
            if result == "different" or left != right:
                raw = "attendance_raw_" + field
                item.setdefault("prior_campus_exceptions", {})[field] = {
                    "tprs": {"row": prior["attendance_row_" + field], "column": prior["attendance_column_" + field],
                             "status": left, "token": prior[raw]},
                    "tapr": {"record": self.columns["attendance_source_record"][i].as_py(), "code": code,
                             "status": right, "token": self.columns[raw][i].as_py(), "operand_statuses": operands},
                }

    def report(self) -> dict[str, Any]:
        return {"tapr_input_sha256": self.digest, "edition": 2026, "comparison_year": 2025,
                "current_status_year": 2026, "cohorts": self.cohorts}


def _printed_grid(body: bytes, campus: str, grid: dict[str, Any]) -> list[list[str]]:
    """Read only the printed TEA grid, independently of the flattened HTML reader."""
    from xml.etree import ElementTree

    preamble, start, rest = body.partition(b"<thead>")
    # The reviewed SAS layout has three title rows and one navigation row.
    # The first seven rows from the header end at the prior chronic rate.
    parts = rest.split(b"</tr>", 7)
    if (not start or b"<thead>" in rest or preamble.count(b"<tr>") != 4
            or preamble.count(b"</tr>") != 4 or len(parts) != 8
            or not preamble.rstrip().endswith(b"</colgroup>")):
        raise ContractError(f"{campus}: unrecognized table boundary or preamble")
    fragment = b"</tr>".join(parts[:7]) + b"</tr>"
    try:
        table = ElementTree.fromstring("<table><thead>" + fragment.replace(b"&nbsp;", b" ").decode("latin-1")
                                       + "</tbody></table>")
    except ElementTree.ParseError as error:
        raise ContractError(f"{campus}: malformed printed attendance table") from error
    if ([node.tag for node in table] != ["thead", "tbody"] or len(table[0]) != 1 or len(table[1]) != 6):
        raise ContractError(f"{campus}: detached attendance table header or body")
    printed: list[list[str]] = []
    for number, row in enumerate([table[0][0], *table[1]], 5):
        title = number in (6, 9)
        if row.tag != "tr" or len(row) != (1 if title else 15):
            raise ContractError(f"{campus}: unexpected printed row {number}")
        for cell in row:
            spans = [(k.lower(), v) for k, v in cell.items() if k.lower() in ("rowspan", "colspan")]
            if (cell.tag != ("th" if number == 5 else "td")
                    or spans != ([("colspan", "15")] if title else [])
                    or any(number != 5 or child.tag != "br" or len(child) for child in cell)):
                raise ContractError(f"{campus}: unexpected cell layout in printed row {number}")
        printed.append([" ".join("".join(cell.itertext()).split()) for cell in row])
    if (printed[0] != ["", "State", "District", "Campus", *grid["population_headers"]]
            or printed[1] != ["Attendance Rate"] or printed[4] != ["Chronic Absenteeism"]):
        raise ContractError(f"{campus}: printed campus columns or measures differ")
    return printed


def _check_local_cells(body: bytes, campus: str, grid: dict[str, Any], rows: dict[int, dict[str, Any]],
                       benchmarks: dict[tuple[int, str], tuple[str, str]]) -> None:
    """Challenge each binding against the source. No secondary observations are emitted."""
    printed = _printed_grid(body, campus, grid)
    if set(rows) != {2025, 2026} or len(benchmarks) != 4:
        raise ContractError(f"{campus}: incomplete campus rate periods or benchmarks")
    for year, offset in ((2026, 0), (2025, 1)):
        row = rows[year]
        if len(row) != 24 * 5:
            raise ContractError(f"{campus}/{year}: incomplete campus rate fields")
        for measure, number in (("attendance", 7 + offset), ("chronic_absence", 10 + offset)):
            source = printed[number - 5]
            if (source[0] != f"{year - 1}-{year % 100:02d}"
                    or benchmarks.get((year, measure)) != (source[1], source[2])):
                raise ContractError(f"{campus}/{year}/{measure}: printed period or benchmarks differ")
            for col, group in enumerate(grid["populations"], 4):
                field = f"{measure}_{group}_percent"
                raw = source[col - 1]
                status = grid["tokens"].get(raw, "observed")
                value = row.get(field)
                value_matches = value is None
                if status == "observed":
                    value_matches = isinstance(value, Decimal) and raw == f"{value}%"
                if (not value_matches or field not in row or row.get("attendance_raw_" + field) != raw
                        or row.get("attendance_status_" + field) != status
                        or row.get("attendance_row_" + field) != number
                        or row.get("attendance_column_" + field) != col):
                    raise ContractError(f"{campus}/{year}/{field}: differs from printed row {number}, column {col}")


def _inspect(evidence: _Evidence, campus: str, receipt: str | None, *,
             controls: _CampusControls | None = None, local: Counter[str] | None = None,
             comparisons: Counter[str] | None = None,
             cell_checks: dict[str, dict[str, Counter[str]]] | None = None) -> dict[str, Any]:
    campus_store, grid = evidence.campuses, evidence.grid
    texas = evidence.reference("S").tokens
    if receipt is None:
        return {"status": "transport_hold"}
    record = campus_store.read_record(receipt)
    if (record["dataset"] != f"reference:tprs-campus-attendance:2026:{campus}"
            or record["source_metadata"].get("notes") != f"Campus roster SHA-256 {_ROSTER}"):
        raise ContractError("Campus receipt does not match the selected dataset and roster")
    item: dict[str, Any] = {"receipt": receipt, "downloaded_at": record["downloaded_at"]}
    body = _body(campus_store, receipt, campus, "C")
    if record["artifact"]["sha256"] == _BROKER_ERROR:
        item["status"] = "transport_hold"
        return item
    benchmarks: dict[tuple[int, str], tuple[str, str]] = {}
    try:
        rows = _read_attendance_report(body, scope="campus", identifier=campus, edition="2026",
                                       url=record["requested_url"], grid=grid, campus_benchmarks=benchmarks)
    except AttendanceIdentityError:
        raise
    except AttendanceReportUnavailable as error:
        item.update(status="publisher_notice", notice=error.notice)
        return item
    except ContractError as error:
        item.update(status="layout_hold", reason=str(error))
        return item
    if cell_checks is not None:
        _check_local_cells(body, campus, grid, rows, benchmarks)
    district = evidence.reference(campus[:6]).tokens
    issues = {}
    for key, tokens in benchmarks.items():
        year, measure = key
        result = "both_match"
        for scope, token, expected in (("state", tokens[0], texas[key]), ("district", tokens[1], district.get(key))):
            status = _compare(token, expected, grid)
            column = f"{year}/{measure}/{scope}"
            if comparisons is not None:
                comparisons[f"{column}/{status}"] += 1
            if status != "equal":
                if result != "different":
                    result = "different" if status == "different" else "incomplete"
                issues[column] = {"campus_report": token, "direct": expected, "status": status}
        bucket = None
        if cell_checks is not None:
            pair = f"{year}/{measure}"
            bucket = cell_checks.setdefault(pair, {}).setdefault(result, Counter())
            bucket["reports"] += 1
        if local is None and bucket is None:
            continue
        for group in grid["populations"]:
            status = rows[year][f"attendance_status_{measure}_{group}_percent"]
            if local is not None:
                local[f"{year}/{measure}/{group}/{status}"] += 1
            if bucket is not None:
                bucket[status] += 1
    item.update(status="benchmark_hold" if issues else "benchmarks_match", exceptions=issues)
    if controls is not None:
        controls.observe(campus, rows, item)
    return item


def audit_campus_attendance(store: ProvenanceStore, *, intake: Path, intake_sha256: str,
                            journal: Path, tapr_input_root: Path | None = None,
                            check_local_cells: bool = False) -> dict[str, Any]:
    """Compare each campus benchmark with the pinned direct reports, without admitting local rates."""
    evidence = _evidence(store, intake, intake_sha256, journal)
    controls = _CampusControls(tapr_input_root, evidence) if tapr_input_root is not None else None
    outcomes, roster = journal / "outcomes", evidence.roster
    pin, selected = _journal(outcomes, roster)
    evidence.reference("S")
    reports: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    local: Counter[str] = Counter()
    comparisons: Counter[str] = Counter()
    cell_checks: dict[str, dict[str, Counter[str]]] | None = {} if check_local_cells else None
    for campus, receipt in selected.items():
        reports[campus] = _inspect(evidence, campus, receipt, controls=controls, local=local,
                                   comparisons=comparisons, cell_checks=cell_checks)
    counts.update(report["status"] for report in reports.values())
    unattempted = sorted(roster - reports.keys())
    counts["unattempted"] = len(unattempted)
    selected_counts = Counter(campus[:6] for campus in selected)
    pending_counts = Counter(campus[:6] for campus in unattempted)
    district_issues = {}
    for district in sorted(selected_counts.keys() | pending_counts.keys()):
        issue = evidence.reference(district).issue
        if issue is not None:
            district_issues[district] = {**issue, "selected": selected_counts[district],
                                         "unattempted": pending_counts[district]}
    if _journal(outcomes, roster)[0] != pin:
        raise ContractError("Campus selection changed during the audit. Retry with a stable journal.")
    return {"schema_version": 1, "roster_sha256": _ROSTER, "journal_sha256": pin, "intake_sha256": intake_sha256,
            "summary": dict(counts), "local_statuses": dict(local), "comparisons": dict(comparisons),
            "reports": reports, "unattempted": unattempted, "district_reference_issues": district_issues,
            **({"local_cell_checks": cell_checks} if check_local_cells else {}),
            **({"campus_controls": controls.report()} if controls is not None else {})}
