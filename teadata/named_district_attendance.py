"""Release the 2024–25 measured rate row from the named 2025–26 district report."""
from __future__ import annotations

from functools import cache
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from .analytical import write_leaf_artifact
from .attendance_chronic import (
    DATASET, RESOURCE, AttendanceReportUnavailable, _LEGEND, _percent, _read_attendance_report,
    definition,
)
from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import BuildRecorder, ContractError, canonical_json
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes

_EDITION = "2026"
_YEAR = 2025
_TABLE = "district_attendance_2025"
_GRAIN = "one publisher roster row per district_number"
_BROKER = "https://rptsvr1.tea.texas.gov/cgi/sas/broker"
_NO_DATA = "There is no data for this district."
_DISTRICT = re.compile(r"[0-9]{6}")
_CONTROLS = {"_service": "marykay", "_debug": "0", "ccyy": _EDITION}
_WITNESSES = {"057829", "105906", "111801", "196902", "227901", "246909"}
_REGIONAL_PROOF = "7d24f5b9cf519084d7ba0993c26c8a71e3ca21b1c76ff6114bea77f3dd1b29e9"
_NOTES = (
    "The named 2025–26 TPRS district report's 2024–25 measurement row. "
    "The published rate uses days present divided by days in membership in grades 1–12. "
    "The district report does not publish the underlying days. The Texas and ESC benchmark columns "
    "are separate from the district and subgroup rates. Six district reports were independently checked "
    "against the previous edition. Scope is the exact 20-ESC publisher roster. The newer measurement row "
    "and the extra G/T column are outside this admission. Use the observation's source row and "
    "column for the location in the publisher report."
)
_INTAKE = "reference:tprs_district_attendance_2025_intake"
_GRID_REFERENCE = "reference:named_district_attendance_chronic_grid"
_GRID_SHA256 = "72c14e3e7bc833f5a28db6e8739d7ae18ca89c9b6db09ab619e5a518b425a8c7"
_INTAKE_FIELDS = {"schema_version", "rosters", "reports", "witnesses", "regions", "state"}
_CHRONIC_NOTES = (
    "Includes the published 2024–25 chronic absence rates for the same 11 population columns. "
    "The same edition’s individual Texas and ESC reports verify the separate benchmark columns. "
    "The 2025–26 measurement row is used for layout and benchmark validation only."
)


@cache
def _grid() -> dict[str, Any]:
    return definition()


def _require(condition: bool, description: str) -> None:
    if not condition:
        raise ContractError(description)


def _publisher(store: ProvenanceStore, receipt: str, controls: dict[str, str]) -> bytes:
    record = store.read_record(receipt)
    params = record["parameters"]
    request = urlsplit(record["requested_url"] or "")
    query = parse_qsl(request.query, keep_blank_values=True)
    retained = params.get("form_controls", [])
    _require(
        record["kind"] == "acquisition" and record["method"] == "download"
        and record["requested_year"] == record["resolved_year"] == 2026
        and record["source_metadata"].get("version") == _EDITION
        and record["requested_url"] == record["resolved_url"]
        and request._replace(query="").geturl() == _BROKER
        and params.get("http_method") == "GET" and params.get("http_status") == 200
        and params.get("form_url") == _BROKER and len(query) == len(retained) == len(controls)
        and dict(query) == dict(retained) == controls,
        "Named TPRS attendance has an unbound publisher request",
    )
    return store.verify_artifact(record["artifact"]["sha256"]).read_bytes()


def _roster(store: ProvenanceStore, receipts: dict[str, str]) -> dict[str, str]:
    _require(set(receipts) == {f"{region:02d}" for region in range(1, 21)}, "Attendance needs all 20 region rosters")
    result: dict[str, str] = {}
    for region, receipt in sorted(receipts.items()):
        control = {**_CONTROLS, "_program": "perfrept.acct_json_response.sas", "prmv_level": "D",
                   "prmv_var": "region", "prmv_text": region}
        rows = json.loads(_publisher(store, receipt, control))
        for item in rows:
            district = item["DISTRICT"]
            _require(bool(_DISTRICT.fullmatch(district)) and item["REGION"] == region
                     and district not in result, "Invalid or duplicate published district roster identity")
            result[district] = region
    return result


def _local_rate(raw: bytes, district: str, region: str, grid: dict[str, Any]) -> tuple[list[str], int, tuple[str, str] | None]:
    rows = _Rows(raw.decode("latin-1")).rows
    _require(["2025-26 Attendance, Graduation, and Dropout Rates"] in rows
             and any(len(row) == 1 and f"({district})" in row[0] for row in rows),
             "Named attendance source has a different district or edition")
    headings = [index for index, row in enumerate(rows) if row == ["Attendance Rate"]]
    absences = [index for index, row in enumerate(rows) if row == [_NO_DATA]]
    if absences:
        _require(len(absences) == 1 and not headings, "Conflicting district absence and attendance observations")
        return [_NO_DATA] * len(grid["populations"]), absences[0] + 1, None
    flattened = " ".join(" ".join(row) for row in rows)
    _require(len(headings) == 1 and all(rule in flattened for rule in _LEGEND),
             "Attendance row or suppression legend is incomplete")
    section, = headings
    header = next((row for row in reversed(rows[:section]) if row and row[0] == ""), [])
    expected = ("", "State", f"Region {region}", "District", *grid["population_headers"], "G/T")
    compact = tuple(value.replace(" ", "") for value in expected)
    _require(tuple(value.replace(" ", "") for value in header) == compact, "Attendance columns or geography differ")
    periods = [(index, row) for index, row in enumerate(rows[section + 1:], section + 1) if row][:2]
    _require([row[0] for _, row in periods] == ["2025-26", "2024-25"]
             and all(len(row) == len(header) for _, row in periods), "Attendance measurement rows differ")
    index, row = periods[1]
    return row[3:-1], index + 1, (row[1], row[2])


def _fields(grid: dict[str, Any], *, chronic: bool = False) -> tuple[str, ...]:
    sections = ("attendance", "chronic_absence") if chronic else ("attendance",)
    return tuple(f"{section}_{group}_percent" for section in sections for group in grid["populations"])


def _support(fields: tuple[str, ...]) -> dict[str, Any]:
    return {"fields": {field: {"raw": "attendance_raw_" + field, "status": "attendance_status_" + field,
            "auxiliary": ["attendance_row_" + field, "attendance_column_" + field]} for field in fields},
            "context": ["attendance_report_receipt", "attendance_report_sha256"]}


def _district_report(store: ProvenanceStore, receipt: str, identifier: str, scope: str) -> tuple[bytes, str]:
    controls = {**_CONTROLS, "_program": "perfrept.perfmast.sas", "lev": scope, "id": identifier,
                "prgopt": "reports/tapr/attendgrad.sas"}
    raw = _publisher(store, receipt, controls)
    return raw, store.read_record(receipt)["requested_url"]


def _witness(store: ProvenanceStore, receipt: str, district: str) -> tuple[bytes, str]:
    record = store.read_record(receipt)
    url = record["requested_url"]
    location = urlsplit(url or "")
    expected = {"_service": "marykay", "_program": "perfrept.perfmast.sas", "lev": "D",
                "id": district, "prgopt": "reports/tapr/attendgrad.sas", "ccyy": "2025"}
    query = parse_qsl(location.query, keep_blank_values=True)
    _require(record["kind"] == "acquisition" and record["method"] == "download"
             and url == record["resolved_url"] and location._replace(query="").geturl() == _BROKER
             and len(query) == len(expected) and dict(query) == expected
             and record["parameters"].get("http_status") == 200,
             "Independent district witness has an unbound publisher request")
    return store.verify_artifact(record["artifact"]["sha256"]).read_bytes(), url


def _table(store: ProvenanceStore, intake: dict[str, Any], grid: dict[str, Any]) -> pa.Table:
    report_grid = definition(_EDITION)
    schema_version = intake.get("schema_version")
    chronic = schema_version == 2
    _require(type(schema_version) is int and schema_version in {1, 2}
             and intake.keys() == (_INTAKE_FIELDS | {"direct"} if chronic else _INTAKE_FIELDS),
             "Unrecognized attendance intake")
    roster = _roster(store, intake["rosters"])
    reports = intake["reports"]
    _require(set(reports) == set(roster) and len(set(reports.values())) == len(roster),
             "Attendance requires one distinct source observation for every publisher roster district")
    _require(set(intake["witnesses"]) == _WITNESSES, "The independently checked districts are missing")
    regional = store.read_record(intake["regions"])["artifact"]["sha256"]
    _require(regional == _REGIONAL_PROOF, "Prior exact published regional comparison differs")
    region_fields = ["region_number", "attendance_raw_attendance_all_students_percent"]
    regional_rows = pq.ParquetFile(store.verify_artifact(regional)).read(columns=region_fields).to_pylist()
    state_record = store.read_record(intake["state"])
    state_raw = store.verify_artifact(state_record["artifact"]["sha256"]).read_bytes()
    prior_state = _read_attendance_report(state_raw, scope="state", identifier="S",
                                          url=state_record["requested_url"], edition="2025", grid=grid)[_YEAR]
    benchmarks = {str(row[region_fields[0]]).zfill(2): (prior_state[region_fields[1]], row[region_fields[1]])
                  for row in regional_rows}
    attendance_fields = _fields(grid)
    population_fields = _fields(grid, chronic=chronic)
    chronic_fields = tuple(field for field in population_fields if field.startswith("chronic_absence_"))
    direct = {}
    if chronic:
        receipts = intake["direct"]
        _require(receipts.keys() == {"S", *intake["rosters"]}
                 and len(set(receipts.values())) == len(receipts)
                 and not set(receipts.values()).intersection(reports.values()),
                 "Chronic absence needs separate direct Texas and ESC publisher reports")
        for identifier, receipt in receipts.items():
            scope = "state" if identifier == "S" else "region"
            report, url = _district_report(store, receipt, identifier, "S" if scope == "state" else "R")
            direct[identifier] = _read_attendance_report(report, scope=scope, identifier=identifier,
                                                         url=url, edition=_EDITION, grid=report_grid)
        _require(all(prior_state["attendance_raw_" + field] == direct["S"][_YEAR]["attendance_raw_" + field]
                     for field in population_fields), "Prior direct Texas rate tokens differ")
    rows = []
    for district, region in sorted(roster.items()):
        receipt = reports[district]
        raw, url = _district_report(store, receipt, district, "D")
        tokens, source_row, benchmark = _local_rate(raw, district, region, grid)
        if benchmark is not None:
            _require(benchmarks.get(region) == benchmark, "Prior published Texas or ESC benchmark disagrees")
        if district in intake["witnesses"]:
            witness_raw, witness_url = _witness(store, intake["witnesses"][district], district)
            older = _Rows(witness_raw.decode("latin-1")).rows
            _require(["2024-25 Attendance, Graduation, and Dropout Rates"] in older
                     and any(len(row) == 1 and f"({district})" in row[0] for row in older),
                     "Prior district witness identifies a different district or report")
            if benchmark is None:
                _require([_NO_DATA] in older, "Prior district absence witness disagrees")
            else:
                prior = _read_attendance_report(witness_raw, scope="district", identifier=district,
                                                url=witness_url, edition="2025", grid=grid)[_YEAR]
                _require(tokens == [prior["attendance_raw_" + field] for field in attendance_fields],
                         "Prior district report tokens differ")
        if chronic:
            controls = {
                (year, section): tuple(direct[place][year][f"attendance_raw_{section}_all_students_percent"]
                                       for place in ("S", region))
                for year in (2025, 2026) for section in ("attendance", "chronic_absence")
            }
            try:
                selected = _read_attendance_report(raw, scope="district", identifier=district, url=url,
                    edition=_EDITION, district_region=region, district_benchmarks=controls, grid=report_grid)[_YEAR]
            except AttendanceReportUnavailable:
                _require(district == "111801" and benchmark is None, "Unexpected district exclusion from chronic absence")
                if district in intake["witnesses"]:
                    try:
                        _read_attendance_report(witness_raw, scope="district", identifier=district,
                                                url=witness_url, edition="2025", grid=grid)
                    except AttendanceReportUnavailable:
                        pass
                    else:
                        raise ContractError("Prior chronic absence exclusion witness disagrees")
                selected = None
            else:
                _require(district != "111801" and benchmark is not None, "Chronic absence district roster changed")
                if district in intake["witnesses"]:
                    _require(all(prior["attendance_raw_" + field] == selected["attendance_raw_" + field]
                                 for field in chronic_fields), "Prior district chronic absence tokens differ")
        row: dict[str, Any] = {"district_number": district, "attendance_report_receipt": receipt,
                               "attendance_report_sha256": sha256(raw).hexdigest()}
        for offset, (field, token) in enumerate(zip(attendance_fields, tokens, strict=True), 4):
            value, status = (None, "missing") if benchmark is None else _percent(token, grid)
            row.update({field: value, "attendance_status_" + field: status,
                        "attendance_raw_" + field: token, "attendance_row_" + field: source_row,
                        "attendance_column_" + field: None if benchmark is None else offset})
        for field in chronic_fields:
            row[field] = None if selected is None else selected[field]
            for support, default in (("raw", _NO_DATA), ("status", "missing"),
                                     ("row", source_row), ("column", None)):
                name = f"attendance_{support}_{field}"
                row[name] = default if selected is None else selected[name]
        rows.append(row)
    return pa.table({
        column: pa.array([row[column] for row in rows], type=pa.decimal128(4, 1) if column in population_fields else None)
        for column in rows[0]
    })


def materialize_named_district_rates(store: ProvenanceStore, intake: Path,
                                     intake_sha256: str, output: Path) -> Path:
    raw = intake.read_bytes()
    _require(sha256(raw).hexdigest() == intake_sha256, "Named attendance intake checksum changed")
    selected = json.loads(raw)
    chronic = selected.get("schema_version") == 2
    grid_bytes = files("teadata").joinpath(RESOURCE).read_bytes() if chronic else None
    if grid_bytes is not None:
        _require(sha256(grid_bytes).hexdigest() == _GRID_SHA256, "District chronic absence semantic grid changed")
    grid = json.loads(grid_bytes) if grid_bytes is not None else _grid()
    table = _table(store, selected, grid)
    metric_fields = _fields(grid, chronic=chronic)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".named-district-attendance-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        target = ProvenanceStore(stage / "provenance")
        report_receipts = tuple(value for _, value in sorted(selected["reports"].items()))
        glossary = grid["glossary_receipt"]
        _require(store.read_record(glossary)["artifact"]["sha256"] == grid["glossary_sha256"],
                 "District attendance glossary differs from reviewed bytes")
        roots = {*report_receipts, *selected["rosters"].values(), *selected["witnesses"].values(),
                 selected["regions"], selected["state"], glossary, *selected.get("direct", {}).values()}
        for receipt in sorted(roots):
            target.copy_record_from(store, receipt)
        hashes = [target.read_record(receipt)["artifact"]["sha256"] for receipt in report_receipts]
        fields = ("district_number", *metric_fields)
        labels = ["District number in report title", "District", *grid["population_headers"]]
        if chronic:
            labels.extend(f"Chronic Absenteeism / {label}" for label in labels[1:])
        schema = stage / "named-district-attendance-columns.json"
        fields_spec = [{"position": index, "field": field, "code": label, "label": label,
                        "disposition": "identity" if index == 1 else "fact",
                        "dictionary_status": "not_applicable" if index == 1 else "not_documented",
                        "publisher_type": None, "publisher_description": None}
                       for index, (field, label) in enumerate(zip(fields, labels, strict=True), 1)]
        schema.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
            "dataset": DATASET, "edition": _EDITION, "source_only": True, "tables": [{
                "table": _TABLE, "header_identity": "position", "input_sha256s": hashes,
                "source_schema_sha256": source_schema_fingerprint(labels, labels),
                "metric_period": {"kind": "school_year", "start_year": 2024, "end_year": _YEAR},
                "fields": fields_spec,
            }],
        }]}))
        def reference(name: str, path: Path) -> str:
            return target.record_acquisition(path, ResolvedDataset(name, "reference", 2026, 2026, "",
                DatasetMetadata(title=name)))
        schema_id = reference("reference:named_district_attendance_columns", schema)
        intake_id = reference(_INTAKE, intake)
        metadata = {
            "title": "TPRS District Attendance and Chronic Absence (2024–25)" if chronic else
                     "TPRS District Attendance Rate (2024–25)", "version": _EDITION,
            "publisher": "Texas Education Agency", "source_url": "https://rptsvr1.tea.texas.gov/perfreport/tprs/tprs_srch.html",
            "period": {"kind": "unknown"}, "identifiers": ["district_number"], "notes": " ".join((_NOTES, _CHRONIC_NOTES)) if chronic else _NOTES,
            "metrics": {field: {"field": field, "unit": "percent"} for field in metric_fields},
            "references": [
                {"reference_id": "schema", "role": "schema", "status": "available", "title": "District rate column crosswalk",
                 "path": schema.name, "reviewed_sha256": sha256(schema.read_bytes()).hexdigest(), "provenance_ids": [schema_id]},
                {"reference_id": "glossary", "role": "glossary", "status": "available", "title": "TPRS glossary, attendance",
                 "url": target.read_record(glossary)["requested_url"], "reviewed_sha256": grid["glossary_sha256"],
                 "provenance_ids": [glossary]},
            ],
        }
        grid_id = None
        if grid_bytes is not None:
            grid_path = stage / "district-attendance-chronic-grid.json"
            grid_path.write_bytes(grid_bytes)
            grid_id = reference(_GRID_REFERENCE, grid_path)
            metadata["references"].append({
                "reference_id": "semantic_grid", "role": "methodology", "status": "available",
                "title": "Reviewed district attendance and chronic absence report grid",
                "path": grid_path.name, "reviewed_sha256": _GRID_SHA256, "provenance_ids": [grid_id],
            })
        cfg = load_config_bytes(canonical_json({"data_sources": {DATASET: {2026: {
            "path": f"provenance/objects/{hashes[0]}", "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": schema.name}}},
        }}}}).encode(), path=stage / "source-config.json")
        source = cfg.resolve_dataset(DATASET, 2026, exact=True, reader_profile="source")
        recorder = BuildRecorder(cfg, target)
        key = EditionKey(DATASET, _EDITION, EditionKey.source_revision(tuple(hashes)), "district", _TABLE, _GRAIN)
        operation = "named_district_attendance_chronic_overlap" if chronic else "named_district_rate_overlap"
        recipe = {"operation": operation, "measurement_school_year": _YEAR,
                  "intake_sha256": intake_sha256, "scope": "district"}
        if grid_id is not None:
            recipe["semantic_grid_sha256"] = _GRID_SHA256
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
            columns=table.column_names, key_columns=["district_number"], rows=table.num_rows, inputs=hashes,
            recipe=recipe, toolchain=toolchain, column_support=_support(metric_fields))
        serialized = canonical_json(contract)
        leaf = stage / (sha256(serialized.encode()).hexdigest() + ".parquet")
        physical = write_leaf_artifact(leaf, table.to_batches(max_chunksize=512 if chronic else None),
                                       contract=contract, batch_bytes=2**20)
        receipt = target.record_processing(dataset=DATASET, inputs=[*sorted(roots), schema_id, intake_id, *([grid_id] if grid_id else [])],
            outputs={"leaf": leaf}, processor=__name__, code_version=recorder.processor_sha256,
            parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
            validation={"district_rate_overlap": True, "rows": table.num_rows})
        ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, serialized, receipt, "leaf")
        recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=report_receipts)
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        DataRelease(manifest, offline=True).verify()
        _install_candidate(stage, output)
    return output / "release.json"


def qualify_named_district_rates(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    release.verify()
    [identifier] = release.catalog.to_dict()["artifacts"]
    ref = release.catalog.artifact_ref(identifier)
    _require(release.offline and (ref.edition.dataset, ref.edition.edition, ref.edition.scope, ref.edition.table) ==
             (DATASET, _EDITION, "district", _TABLE), "Unexpected district attendance release identity")
    records = store.verify_record_closure([ref.processing_id])
    [document] = [row for row in records.values() if row["dataset"] == _INTAKE]
    processing = records[ref.processing_id]
    original = json.loads(store.verify_artifact(document["artifact"]["sha256"]).read_bytes())
    chronic = original["schema_version"] == 2
    if chronic:
        methodologies = [record for record in records.values() if record["dataset"] == _GRID_REFERENCE]
        _require(len(methodologies) == 1 and methodologies[0]["artifact"]["sha256"] == _GRID_SHA256
                 and processing["parameters"]["recipe"].get("semantic_grid_sha256") == _GRID_SHA256,
                 "District chronic absence release lacks its exact semantic grid")
        grid = json.loads(store.verify_artifact(_GRID_SHA256).read_bytes())
    else:
        grid = _grid()
    metric_fields = _fields(grid, chronic=chronic)
    operation = "named_district_attendance_chronic_overlap" if chronic else "named_district_rate_overlap"
    metadata_bytes = release.catalog.edition_metadata_bytes(ref.edition.identity)
    embedded = json.loads(metadata_bytes)["provenance"]
    _require(processing.get("processor") == __name__
             and processing["code_version"] == ref.contract["producer"]["code_sha256"]
             and processing["parameters"]["toolchain"] == ref.contract["producer"]["toolchain"]
             and records == embedded and ref.contract["column_support"] == _support(metric_fields)
             and processing["parameters"]["recipe"]["operation"] == operation
             and processing["parameters"]["recipe"]["intake_sha256"] == document["artifact"]["sha256"],
             "District attendance release provenance or field support differs")
    original_roots = {*original["reports"].values(), *original["rosters"].values(),
                      *original["witnesses"].values(), original["state"], original["regions"],
                      grid["glossary_receipt"], *original.get("direct", {}).values()}
    _require(original_roots <= records.keys()
             and records[grid["glossary_receipt"]]["artifact"]["sha256"] == grid["glossary_sha256"],
             "District attendance release omits original scientific evidence")
    expected = _table(store, original, grid)
    actual = release.table(ref.edition).to_arrow().select(expected.column_names).replace_schema_metadata(None)
    raw_leaf = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
    periods = release.catalog._field_periods(ref.edition, metric_fields)
    metadata = release.catalog.metadata(DATASET, edition=ref.edition)
    _require(actual.equals(expected) and raw_leaf.equals(expected)
             and all(metadata.metrics[field].unit == "percent" for field in metric_fields)
             and all(period.kind == "school_year" and period.end_year == _YEAR for period in periods.values()), "District rate tokens, source coordinates or measurement year differ")
    return {"status": "PASS_REVIEWED_NATIVE", "scope": "district", "period": _YEAR,
            "roster_count": actual.num_rows, "manifest_sha256": release.manifest_sha256}
