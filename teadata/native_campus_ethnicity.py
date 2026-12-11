"""Replay TEA's two historical campus ethnicity layouts against October controls."""

from collections import defaultdict
from hashlib import sha256
from html import unescape
from importlib.resources import files
import json
from pathlib import Path
import re
from typing import Any

import pyarrow as pa

from .manifest import canonical_json
from .native_geography_enrollment import (
    ProjectedMetric, Projection, _require, prepare_projection_bundle, qualify_projection_bundle,
)
from .native_historical_demographics import ETHNICITY_FIELDS, Count, _counts
from .native_historical_enrollment import ReportingPlace, _MASK, _report
from .provenance import ProvenanceStore
from .release import DataRelease

DATASET = "campus_peims_historical_ethnicity"


def _fingerprint(rows: list) -> str:
    return sha256(canonical_json(sorted(rows)).encode()).hexdigest()


def _controls(rows: dict[str, ReportingPlace]) -> dict[str, Any]:
    """Compare only complete cells. Never infer a count for an omitted or masked category."""
    by_district: dict[str, list[ReportingPlace]] = defaultdict(list)
    totals = []
    labels: set[str] = set()
    for campus, row in rows.items():
        by_district[campus[:6]].append(row)
        labels.update(row.cells)
        if row.cells.keys() == ETHNICITY_FIELDS.keys() and row.total is not None:
            totals.append((campus, row.total))
    _require(labels == ETHNICITY_FIELDS.keys(), "Unexpected PEIMS campus ethnicity categories.")
    groups = []
    for district, campuses in by_district.items():
        for label in ETHNICITY_FIELDS:
            if all(label in row.cells and row.cells[label][0] != _MASK for row in campuses):
                groups.append((district, label, sum(int(row.cells[label][0]) for row in campuses)))
    return {"campuses": len(rows), "roster_sha256": _fingerprint(list(rows)),
            "campus_totals": len(totals), "campus_totals_sha256": _fingerprint(totals),
            "district_groups": len(groups), "district_groups_sha256": _fingerprint(groups)}


def _projection(paths: dict[str, Path], year: int, witness: dict[str, Any]) -> Projection:
    _require(year in range(2013, 2019), "Unreviewed campus ethnicity period.")
    report, method = f"campus-enrollment-{year}-ethnicity.csv", f"peims-about-{year}.html"
    text = paths[method].read_bytes().decode("cp1252", errors="replace")
    description = " ".join(unescape(re.sub("<[^>]*>", " ", text)).split())
    _require(all(term in description for term in (f"{year - 1}-{year}", "membership", "masked", "October"))
             and (_MASK in description or "bottom of each report" in description),
             f"PEIMS campus reporting notes changed for {year}.")
    rows = _report(paths[report], year, "campus", "ethnicity")
    _require(_controls(rows) == witness["checks"], f"Campus roster or disclosed October controls differ for {year}.")
    codes = sorted(rows)
    columns = {"campus_number": pa.array(codes), "publisher_campus_name": pa.array([rows[k].name for k in codes])}
    grouped = year in (2017, 2018)
    if grouped:
        columns["publisher_grade_group"] = pa.array([rows[k].grade_group for k in codes])
    selector = 9 if grouped else 8
    layout = {"version": 2 if grouped else 1, "header_row": 5, "campus_column": 7,
              "selector": {"name": "Ethnicity Name", "column": selector, "values": ETHNICITY_FIELDS},
              "measure": {"name": "Enrollment by Ethnicity", "column": selector + 1},
              "mask": _MASK}
    metrics = []
    for label, field in ETHNICITY_FIELDS.items():
        cells = [rows[k].cells.get(label, (None, None)) for k in codes]
        _counts(columns, field, [Count(raw, None if raw in (None, _MASK) else int(raw), line) for raw, line in cells])
        code = f"Enrollment by Ethnicity [{selector + 1}] · Ethnicity Name [{selector}] = {label}"
        metrics.append(ProjectedMetric(field, code, f"Enrollment by Ethnicity · {label}", "count", "integer"))
    notes = (f"October enrollment includes students in and outside membership. CSV header on line 5. "
             f"Campus Number is column 7. Ethnicity Name in column {selector} selects Enrollment by Ethnicity "
             f"in column {selector + 1}. Field positions refer to the pivot. Record numbers are original CSV lines. "
             "TEA masks counts with -9999999. An omitted category has no value or source line.")
    table = pa.Table.from_batches(pa.table(columns).to_batches(max_chunksize=2048))
    return Projection(DATASET, "campus", year, (report, method), "campus_number",
                      "PEIMS October enrollment by ethnicity", notes, table, table_name="ethnicity",
                      operation="read_historical_peims_ethnicity", metrics=tuple(metrics),
                      evidence={"layout": layout, "witness": witness})


def _replay(store: ProvenanceStore) -> tuple[dict, dict, tuple[Projection, ...]]:
    reference = json.loads(files("teadata").joinpath("reference_cases/campus_ethnicity.json").read_bytes())
    registry = reference["inputs"]
    paths = {name: store.verify_artifact(info["sha256"]) for name, info in registry.items()}
    for name, info in registry.items():
        record = store.read_record(info["receipt"])
        _require(record["artifact"]["sha256"] == info["sha256"] and record["requested_url"] == info["url"]
                 and all(record.get(k) == info[k] for k in ("resolved_url", "downloaded_at", "parameters"))
                 and paths[name].stat().st_size == info["bytes"], f"Changed PEIMS input identity for {name}.")
    projections = tuple(_projection(paths, year, {
        "manifest_sha256": reference["control_manifest_sha256"],
        "district_report_sha256": reference["district_report_sha256"][str(year)],
        "checks": reference["controls"][str(year)],
    }) for year in range(2013, 2019))
    return registry, paths, projections


def prepare_campus_ethnicity(store: ProvenanceStore, output: Path) -> Path:
    registry, paths, projections = _replay(store)
    return prepare_projection_bundle(paths, output, registry, projections, publisher_replay=True,
        evidence_store=store, crosswalk_source=DATASET, crosswalk_title="PEIMS campus ethnicity pivot fields")


def qualify_campus_ethnicity(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    registry, _, projections = _replay(store)
    return qualify_projection_bundle(release, store, registry, projections, publisher_replay=True)
