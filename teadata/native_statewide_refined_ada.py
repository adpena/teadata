"""Replay exact Line 1 values from captured Texas Statewide Summary of Finances."""

from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re

import pyarrow as pa

from .native_geography_enrollment import Projection, _require
from .sof_attendance import SOFAttendanceRevision, read_sof_attendance

FIELD = "refined_ada"
_RUNS = {
    "47422": (2026, "OCT 16, 2026", "Near Final", "NF", SOFAttendanceRevision.NOVEMBER_2026),
    "47562": (2027, "NOV 10, 2026", "Preliminary", "DPE", SOFAttendanceRevision.FY2027_PRELIMINARY),
    "47639": (2026, "NOV 24, 2026", "Near Final", "NF", None),
    "47605": (2027, "NOV 18, 2026", "Preliminary", "DPE", None),
}
_SOURCE = "https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run={}&charters=N&format=html"
_ROW = "Refined Average Daily Attendance (ADA)"


def replay_statewide_refined_ada(paths: dict[str, Path]) -> tuple[Projection, ...]:
    result: list[Projection] = []
    for run, (year, update, status, second, comparison) in _RUNS.items():
        filename = f"statewide-sof-{run}.json"
        report = json.loads(paths[filename].read_bytes())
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
