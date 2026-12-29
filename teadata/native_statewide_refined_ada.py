"""Replay exact Line 1 values from captured Texas Statewide Summary of Finances."""

from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from importlib.resources import files
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

import pyarrow as pa

from .manifest import ContractError
from .native_geography_enrollment import Projection, _require, prepare_projection_bundle, qualify_projection_bundle
from .sof_attendance import SOFAttendanceRevision, read_sof_attendance

if TYPE_CHECKING:
    from .provenance import ProvenanceStore
    from .release import DataRelease

FIELD = "refined_ada"
FINAL_DATASET = "summary_of_finances_statewide_later_run_final"
_ARCHIVE_ROUTE = "https://tealprod.tea.state.tx.us/Tea.FspReports.Web/dashboard?rpt=StatewideSummaryOfFinances&cat=SummaryOfFinance"
_RUNS = {
    "47422": (2026, "OCT 16, 2026", "Near Final", "NF", SOFAttendanceRevision.NOVEMBER_2026),
    "47562": (2027, "NOV 10, 2026", "Preliminary", "DPE", SOFAttendanceRevision.FY2027_PRELIMINARY),
    "47639": (2026, "NOV 24, 2026", "Near Final", "NF", None),
    "47605": (2027, "NOV 18, 2026", "Preliminary", "DPE", None),
}
_SOURCE = "https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run={}&charters=N&format=html"
_ROW = "Refined Average Daily Attendance (ADA)"


def _final_report_line(rows: list[tuple[str | None, ...]], year: int, run: str, column: int,
                       last_update: str, source_row: int) -> str:
    matches = [index for index, row in enumerate(rows) if len(row) > 1 and (row[1] or "").strip() == _ROW]
    _require(len(matches) == 1 and matches[0] > 0, f"Expected one statewide Refined ADA row for run {run}.")
    line = matches[0]
    headings = {cell.strip() for row in rows[:line] for cell in row if cell}
    _require({f"{year - 1}-{year} Statewide Summary of Finances", "Payment Cycle: Final",
              f"Run ID: {run}", last_update} <= headings,
             f"Unexpected Final statewide SOF identity for school year {year}, run {run}.")
    _require(line + 1 == source_row, f"Unexpected physical statewide SOF Line 1 row for run {run}.")
    _require(0 <= column < min(len(rows[line]), len(rows[line - 1])),
             f"Missing Final statewide SOF estimate column for run {run}.")
    token = rows[line][column]
    _require((rows[line][0] or "").strip() == "1." and (rows[line - 1][column] or "").strip() == "Final"
             and token is not None and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token) is not None,
             f"Unexpected Final statewide SOF Line 1 cell for run {run}.")
    assert token is not None
    return token


def _final_statewide_inputs(store: ProvenanceStore) -> tuple[dict, dict, tuple[Projection, ...]]:
    # The native Excel reader stays in the maintenance extra. Opening or querying
    # a release only needs the already materialized Arrow data.
    import fastexcel

    contract = json.loads(files("teadata").joinpath("reference_cases/sof_statewide_final.json").read_bytes())
    reports = contract["reports"]
    _require(contract["schema_version"] == 1 and [report["year"] for report in reports] == list(range(2013, 2026)),
             "Unexpected archived Final statewide SOF source coverage.")
    paths = {}
    registry = {}
    projections = []
    for report in reports:
        year, run = report["year"], report["run"]
        names = (f"sof-state-final-{run}.xls", f"sof-state-run-list-{run}.json")
        receipts = {name: report[key] for name, key in zip(names, ("workbook", "selector"), strict=True)}
        records = store.verify_record_closure([source["receipt"] for source in receipts.values()])
        for name, source in receipts.items():
            record = records[source["receipt"]]
            _require(record["artifact"]["size_bytes"] == source["bytes"]
                     and record["artifact"]["sha256"] == source["sha256"]
                     and record.get("downloaded_at") == source["downloaded_at"]
                     and record["requested_year"] == record["resolved_year"] == year
                     and record["source_metadata"]["source_url"] == _ARCHIVE_ROUTE,
                     f"Original statewide SOF artifact receipt differs for run {run}.")
            paths[name] = store.verify_artifact(source["sha256"])
            registry[name] = {**source, "url": _ARCHIVE_ROUTE}
        menu = json.loads(paths[names[1]].read_bytes())
        entry = [row for row in menu["publisher_rows"] if row[0] == run]
        _require((menu["year"], menu["product"], menu["selected_run"], menu["publisher_status"])
                 == (year, "Statewide Summary of Finances", run, "Final")
                 and menu["report_route"] == _ARCHIVE_ROUTE
                 and len(entry) == 1 and entry[0][1:3] == [menu["publisher_report_date"], "Final"],
                 f"Retained statewide SOF menu does not identify the Final run {run}.")
        witness = report["line_1_final"]
        coordinate = re.fullmatch(r"([A-Z])([1-9][0-9]*)", witness["cell"])
        if coordinate is None:
            raise ContractError(f"Invalid physical SOF Line 1 cell for run {run}.")
        column, row = coordinate.groups()
        workbook = fastexcel.read_excel(paths[names[0]].read_bytes())
        sheet = workbook.load_sheet("Sheet1", header_row=None, skip_rows=0, n_rows=16, dtypes="string").to_arrow()
        token = _final_report_line([tuple(values.values()) for values in sheet.to_pylist()],
                                   year, run, ord(column) - ord("A"), report["last_update"], int(row))
        _require(float(token).hex() == witness["binary64"], f"Original statewide SOF Line 1 value differs for run {run}.")
        value = Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        table = pa.table({
            "state_code": ["TX"], FIELD: pa.array([value], type=pa.decimal128(12, 3)),
            FIELD + "_raw": [token], FIELD + "_status": ["observed"], "publisher_binary64": [witness["binary64"]],
            "publisher_record": pa.array([int(row)], type=pa.int64()),
            "publisher_locator": [f'Sheet1!{witness["cell"]}'],
        })
        title = f"Texas Statewide Summary of Finances · Final · run {run}"
        notes = (f"Direct Statewide Summary of Finances, Line 1, Final run {run}, last update "
                 f"{report['last_update']}. Refined ADA is a funding attendance equivalent. "
                 "The direct statewide estimate has its own publication run and reporting scope.")
        projections.append(Projection(FINAL_DATASET, "state", year, names, "state_code", title, notes,
                                      table, FIELD, "Line 1 Final", "attendance_equivalent", run, "Final"))
    return paths, registry, tuple(projections)


def prepare_statewide_final_ada(store: ProvenanceStore, output: Path) -> Path:
    """Materialize the audited Final statewide Line 1 series from retained publisher bytes."""
    paths, registry, projections = _final_statewide_inputs(store)
    return prepare_projection_bundle(paths, output, registry, projections, publisher_replay=True,
                                     evidence_store=store, crosswalk_source="statewide_sof_final",
                                     crosswalk_title="Final Statewide Summary of Finances Line 1 crosswalk")


def qualify_statewide_final_ada(release: DataRelease, store: ProvenanceStore) -> dict:
    """Require the original receipts and replay the report, estimate heading and values."""
    _, registry, projections = _final_statewide_inputs(store)
    result = qualify_projection_bundle(release, store, registry, projections, publisher_replay=True)
    expected = {str(spec.year): {registry[name]["receipt"] for name in spec.names} for spec in projections}
    for identity in release.catalog.to_dict()["artifacts"]:
        key = release.catalog.artifact_ref(identity).edition
        view = release.table(key)
        actual = set()
        for item in view.provenance().to_dict()["edition_acquisitions"]:
            bound = store.read_record(item["record_id"])
            original, = bound["source_metadata"]["provenance_ids"]
            original_record = store.read_record(original)
            _require(all(bound["artifact"][key] == original_record["artifact"][key]
                         for key in ("sha256", "size_bytes"))
                     and all(bound[key] == original_record[key]
                             for key in ("downloaded_at", "requested_url", "resolved_url", "response_headers")),
                     "Rebound SOF source evidence differs from its original acquisition.")
            actual.add(original)
        _require(actual == expected[key.edition],
                 "The statewide Final edition must retain its original workbook and selector receipts.")
    return result


def statewide_line_one_tokens(report: dict, *, run: str, year: int, update: str,
                              status: str, second: str) -> tuple[str, str]:
    """Validate the rendered report identity and ordered Line 1 cells before comparison."""
    _require(report["source"] == _SOURCE.format(run) and report["run"] == run
             and report["capture"] == "Rendered publisher report"
             and datetime.fromisoformat(report["observed_utc"]).utcoffset() is not None,
             f"Unexpected statewide SOF report identity for run {run}.")
    expected = [
        f"  - generic: {year - 1} - {year}",
        f'- generic: "Last Update: {update}"',
        f"- strong: {status}",
        f'- strong: "{run}"',
        "- generic: LPE",
        f"- generic: {second}",
    ]
    heading = report["heading"]
    _require(all(heading.count(line) == 1 for line in expected)
             and heading.index(expected[-2]) < heading.index(expected[-1])
             and "  - text: Statewide Summary of Finances" in heading,
             f"Unexpected statewide SOF headings for run {run}.")
    tokens = [match[1] for line in report["line_1"]
              if (match := re.fullmatch(r'      - gridcell "([0-9]{1,3}(?:,[0-9]{3})+\.[0-9]{3})"', line))]
    _require(len(tokens) == 2
             and report["line_1"][0] == f'    - row "1. {_ROW} {tokens[0]} {tokens[1]}":',
             f"Unexpected statewide SOF Line 1 for run {run}.")
    return tokens[0], tokens[1]


def replay_statewide_refined_ada(paths: dict[str, Path]) -> tuple[Projection, ...]:
    result: list[Projection] = []
    for run, (year, update, status, second, comparison) in _RUNS.items():
        filename = f"statewide-sof-{run}.json"
        report = json.loads(paths[filename].read_bytes())
        tokens = statewide_line_one_tokens(report, run=run, year=year, update=update, status=status, second=second)
        workbook = f"sof-workbook-{year}.xlsx"
        controls = read_sof_attendance(paths[workbook], revision=comparison) if comparison is not None else {}
        for basis, token in zip(("LPE", second), tokens, strict=True):
            value = Decimal(token.replace(",", ""))
            sheet = f"inputs_{basis.lower()}"
            names = (filename,)
            if sheet in controls:
                count_field = f"{sheet}_ada_tot_refined"
                observed = sum((cell for cell in controls[sheet][count_field].to_pylist() if cell is not None), Decimal(0))
                _require(value == observed.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP),
                         f"Statewide SOF run {run}, {basis} differs from the same-run workbook at published precision.")
                names += (workbook,)
            series = "workbook_run" if comparison is not None else "later_run"
            notes = (f"Statewide Summary of Finances, Line 1, {basis}, {status} run {run}, last update "
                     f"{update}. Observed in the public rendered report on {report['observed_utc'][:10]}. "
                     "Refined ADA is a funding attendance equivalent.")
            if comparison is None:
                notes += " This later statewide run has no matching reporting entity workbook in this release."
            elif basis == "NF":
                notes += " TEA labels this statewide column NF. Its estimate basis is retained separately from DPE."
            else:
                notes += " The same publication run's reporting entity workbook sums to this figure at published precision."
            table = pa.table({
                "state_code": ["TX"],
                FIELD: pa.array([value], type=pa.decimal128(12, 3)),
                FIELD + "_raw": [token],
                FIELD + "_status": ["observed"],
                "publisher_record": pa.array([1], type=pa.int64()),
                "publisher_locator": [f"Line 1, {basis}, run {run}"],
            })
            result.append(Projection(f"summary_of_finances_statewide_{series}_{basis.lower()}", "state", year,
                names, "state_code", f"Texas Statewide Summary of Finances · {basis} · run {run}", notes,
                table, FIELD, f"Line 1 {basis}", "attendance_equivalent", run, status))
    return tuple(result)
