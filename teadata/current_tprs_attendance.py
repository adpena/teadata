"""Prepare a replayable 2025–26 TPRS rate candidate from directly published reports."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa

from .analytical import write_leaf_artifact
from .attendance_chronic import (
    DATASET, AttendanceReportUnavailable, _CURRENT_LAYOUT_SHA256, _layout, _read_attendance_report,
)
from .column_schema import _unique_object, source_schema_fingerprint
from .dataset_metadata import STATEWIDE_SINGLETON_GRAIN, ArtifactRef, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import BuildRecorder, ContractError, canonical_json
from .named_district_attendance import _CONTROLS, _publisher, _roster
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes


_YEAR = 2026
_DECEMBER_19_INTAKE = "b53eee6ead85731cd607800a54b114733131ce9d88467e52d21849bf77bd068e"
_COORDINATES = {"state": None, "region": "region_number", "district": "district_number"}
_CODES = {"state": "S", "region": "R", "district": "D"}
_INPUT = "reference:tprs_attendance_2026_intake"
_NOTE = (
    "Local percentages published in the named 2025–26 TPRS reports. "
    "Texas and ESC comparisons use independent direct publisher reports. "
    "Original raw tokens and publication coordinates are preserved, including the district no-data notice. "
    "See the 2025–26 TAPR glossary for grades, enrollment duration and denominators."
)


@dataclass(frozen=True)
class _Projection:
    table: pa.Table
    reports: tuple[str, ...]
    roots: frozenset[str]


def _columns(grid: dict[str, Any]) -> dict[str, str]:
    populations = dict(zip(grid["populations"], ("All students", *grid["population_headers"]), strict=True))
    return {f"{prefix}_{group}_percent": f"{section} / {label}"
            for section, prefix in grid["sections"].items() for group, label in populations.items()}


def _support(columns: dict[str, str]) -> dict[str, Any]:
    return {"fields": {field: {"raw": "attendance_raw_" + field, "status": "attendance_status_" + field,
                "auxiliary": ["attendance_row_" + field, "attendance_column_" + field]} for field in columns},
            "context": ["attendance_report_receipt", "attendance_report_sha256"]}


def _missing_row(error: AttendanceReportUnavailable, columns: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in columns:
        result.update({field: None, "attendance_raw_" + field: error.notice,
                       "attendance_status_" + field: "missing", "attendance_row_" + field: error.source_row,
                       "attendance_column_" + field: None})
    return result


def _project(store: ProvenanceStore, document: dict[str, Any], grid: dict[str, Any],
             columns: dict[str, str]) -> dict[str, _Projection]:
    if document.get("schema_version") != 1 or document.keys() != {"schema_version", "direct", "districts", "rosters"}:
        raise ContractError("Unrecognized 2026 named attendance intake")
    roster = _roster(store, document["rosters"])
    direct = document["direct"]
    district_reports = document["districts"]
    regions = sorted(document["rosters"])
    all_reports = (*direct.values(), *district_reports.values())
    if (direct.keys() != {"S", *regions} or len(roster) != 1202 or district_reports.keys() != roster.keys()
            or len(set(all_reports)) != len(all_reports)):
        raise ContractError("2026 attendance requires one distinct acquisition for each publisher roster entry")

    projected: dict[str, _Projection] = {}
    direct_rows: dict[str, dict[int, dict[str, Any]]] = {}
    for scope, reports in (("state", {"S": direct["S"]}),
                           ("region", {region: direct[region] for region in regions}),
                           ("district", district_reports)):
        rows = []
        for identifier, receipt in sorted(reports.items()):
            controls = {**_CONTROLS, "_program": "perfrept.perfmast.sas", "lev": _CODES[scope], "id": identifier,
                        "prgopt": "reports/tapr/attendgrad.sas"}
            raw = _publisher(store, receipt, controls)
            record = store.read_record(receipt)
            region = roster[identifier] if scope == "district" else None
            benchmark = None if region is None else {
                (year, prefix): (direct_rows["S"][year][token], direct_rows[region][year][token])
                for year in grid["measurement_years"] for prefix in grid["sections"].values()
                for token in (f"attendance_raw_{prefix}_all_students_percent",)
            }
            try:
                selected = _read_attendance_report(raw, scope=scope, identifier=identifier,
                    url=record["requested_url"], edition="2026", district_region=region, district_benchmarks=benchmark,
                    grid=grid)
            except AttendanceReportUnavailable as error:
                if (scope, identifier) != ("district", "111801"):
                    raise ContractError("Unexpected publisher exclusion in 2026 attendance roster") from error
                values = _missing_row(error, columns)
            else:
                if (scope, identifier) == ("district", "111801"):
                    raise ContractError("2026 attendance exclusion witness changed")
                if scope != "district":
                    direct_rows[identifier] = selected
                values = selected[_YEAR]
            identity = {key: identifier} if (key := _COORDINATES[scope]) else {}
            rows.append({**identity, **values, "attendance_report_receipt": receipt,
                         "attendance_report_sha256": record["artifact"]["sha256"]})
        arrays = {name: pa.array([row[name] for row in rows],
                  type=pa.decimal128(4, 1) if name in columns else None) for name in rows[0]}
        roots = set(reports.values())
        if scope == "district":
            roots.update(direct.values())
            roots.update(document["rosters"].values())
        projected[scope] = _Projection(pa.table(arrays), tuple(receipt for _, receipt in sorted(reports.items())),
                                       frozenset(roots))

    return projected


def _check_controls(projected: dict[str, _Projection], intake_sha256: str) -> None:
    # TEA revised chronic absence under the same edition. Bind the complete
    # replacement set to its sealed intake, never to a date or observed rate.
    chronic_rates = (("17.1%", "17.0%", "22.0%", "12.6%") if intake_sha256 == _DECEMBER_19_INTAKE
                     else ("16.5%", "16.5%", "21.5%", "12.1%"))
    controls = (("state", None, "94.1%"), ("region", "04", "94.1%"),
                ("district", "227901", "92.8%"), ("district", "057829", "94.7%"))
    for (scope, identifier, attendance), chronic in zip(controls, chronic_rates, strict=True):
        table = projected[scope].table
        key = _COORDINATES[scope]
        position = table[key].to_pylist().index(identifier) if key is not None else 0
        if (table["attendance_raw_attendance_all_students_percent"][position].as_py(),
                table["attendance_raw_chronic_absence_all_students_percent"][position].as_py()) != (attendance, chronic):
            raise ContractError("2026 attendance differs from a frozen direct publisher control")


def _table_name(scope: str) -> str:
    return f"{scope}_attendance_{_YEAR}"


def _hashes(store: ProvenanceStore, projection: _Projection) -> tuple[str, ...]:
    return tuple(store.read_record(receipt)["artifact"]["sha256"] for receipt in projection.reports)


def _reference(store: ProvenanceStore, path: Path, dataset: str) -> str:
    return store.record_acquisition(path, ResolvedDataset(dataset, "reference", _YEAR, _YEAR, "",
                                                         DatasetMetadata(title=dataset)))


def materialize_current_attendance(store: ProvenanceStore, *, intake: Path, intake_sha256: str, output: Path) -> dict[str, Any]:
    """Build a private candidate with exact inputs and no overlapping earlier-period leaves."""
    payload = intake.read_bytes()
    if sha256(payload).hexdigest() != intake_sha256:
        raise ContractError("2026 attendance intake differs from its sealed identity")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    layout = _layout(str(_YEAR))
    grid = json.loads(layout)
    glossary_id = grid["glossary_receipt"]
    glossary = store.read_record(glossary_id)
    if glossary["artifact"]["sha256"] != grid["glossary_sha256"]:
        raise ContractError("2026 attendance glossary differs from its reviewed publisher bytes")
    store.verify_artifact(grid["glossary_sha256"])
    columns = _columns(grid)
    projections = _project(store, json.loads(payload, object_pairs_hook=_unique_object), grid, columns)
    _check_controls(projections, intake_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".current-attendance-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        target = ProvenanceStore(stage / "provenance")
        target.copy_record_from(store, glossary_id)
        for receipt in sorted(set().union(*(projection.roots for projection in projections.values()))):
            target.copy_record_from(store, receipt)
        sealed_intake = stage / "intake.json"
        sealed_intake.write_bytes(payload)
        intake_id = _reference(target, sealed_intake, _INPUT)
        layout_path = stage / "attendance-2026-layout.json"
        layout_path.write_bytes(layout)
        layout_id = _reference(target, layout_path, "reference:tprs_attendance_2026_layout")
        hashes = {scope: _hashes(target, projection) for scope, projection in projections.items()}
        mappings = []
        for scope, parts in hashes.items():
            header = {**({key: scope.title() + " number in named report"} if (key := _COORDINATES[scope]) else {}),
                      **columns}
            labels = list(header.values())
            mappings.append({"table": _table_name(scope), "header_identity": "position", "input_sha256s": list(parts),
                "source_schema_sha256": source_schema_fingerprint(labels, labels),
                "metric_period": {"kind": "school_year", "start_year": 2025, "end_year": _YEAR},
                "fields": [{"position": index, "field": field, "code": label, "label": label,
                            "disposition": "identity" if field == key else "fact",
                            "dictionary_status": "not_applicable" if field == key else "not_documented",
                            "publisher_type": None, "publisher_description": None}
                           for index, (field, label) in enumerate(header.items(), 1)]})
        schema = stage / "attendance-2026-columns.json"
        schema.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [
            {"dataset": DATASET, "edition": "2026", "source_only": True, "tables": mappings}]}))
        schema_id = _reference(target, schema, "reference:tprs_attendance_2026_columns")
        metadata = {"title": "2025–26 TPRS Attendance Rate and Chronic Absenteeism", "version": "2026",
                    "publisher": "Texas Education Agency", "period": {"kind": "unknown"}, "notes": _NOTE,
                    "source_url": "https://rptsvr1.tea.texas.gov/perfreport/tprs/tprs_srch.html",
                    "identifiers": ["region_number", "district_number"],
                    "metrics": {field: {"field": field, "unit": "percent"} for field in columns},
                    "references": [{"reference_id": "schema", "role": "schema", "status": "available",
                        "path": schema.name, "reviewed_sha256": sha256(schema.read_bytes()).hexdigest(),
                        "provenance_ids": [schema_id]}, {"reference_id": "report_layout", "role": "source_notes",
                        "status": "available", "title": "2025–26 TPRS report layout and disclosure symbols",
                        "path": layout_path.name, "reviewed_sha256": _CURRENT_LAYOUT_SHA256, "provenance_ids": [layout_id]},
                        {"reference_id": "glossary", "role": "glossary", "status": "available",
                         "title": grid["glossary_locator"], "url": glossary["requested_url"],
                         "reviewed_sha256": grid["glossary_sha256"], "provenance_ids": [glossary_id]}]}
        config = load_config_bytes(canonical_json({"data_sources": {DATASET: {_YEAR: {
            "path": f"provenance/objects/{hashes['state'][0]}", "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": schema.name}}},
        }}}}).encode(), path=stage / "source-config.json")
        source = config.resolve_dataset(DATASET, _YEAR, exact=True, reader_profile="source")
        recorder = BuildRecorder(config, target)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        editions: dict[str, EditionKey] = {}
        for scope, projection in projections.items():
            table = projection.table
            identity = _COORDINATES[scope]
            grain = f"one publisher row per {identity}" if identity else STATEWIDE_SINGLETON_GRAIN
            key = EditionKey(DATASET, "2026", EditionKey.source_revision(hashes[scope]), scope, _table_name(scope), grain)
            editions[scope] = key
            recipe = {"operation": "named_attendance_chronic_rates_2026", "intake_sha256": intake_sha256,
                      "layout_sha256": _CURRENT_LAYOUT_SHA256, "scope": scope, "measurement_school_year": _YEAR}
            contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=[identity] if identity else [], rows=table.num_rows,
                inputs=list(hashes[scope]), recipe=recipe, toolchain=toolchain, column_support=_support(columns))
            serialized = canonical_json(contract)
            leaf = stage / (sha256(serialized.encode()).hexdigest() + ".parquet")
            physical = write_leaf_artifact(leaf, table.to_batches(max_chunksize=256), contract=contract, batch_bytes=2**20)
            processing = target.record_processing(dataset=DATASET, inputs=[*sorted(projection.roots), schema_id, intake_id, layout_id, glossary_id],
                outputs={"leaf": leaf}, processor=__name__, code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation={"candidate": True, "publisher_benchmark_comparison": scope == "district"})
            ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, serialized, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=projection.reports)
        release = DataRelease(publish_release(stage, recorder.catalog(schema_version=4), schema_version=4), offline=True)
        release.verify()
        for scope, projection in projections.items():
            observation = release.table(editions[scope]).to_arrow()
            if not observation.select(projection.table.column_names).replace_schema_metadata(None).equals(projection.table):
                raise ContractError("2026 attendance candidate changed published values, statuses or coordinates")
        _install_candidate(stage, output)
    return {"status": "PREPARED_CURRENT_ATTENDANCE", "manifest_sha256": release.manifest_sha256,
            "measurement_school_year": _YEAR, "rows": {scope: item.table.num_rows for scope, item in projections.items()}}


def qualify_current_attendance(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    """Replay the December reports from retained evidence against physical and public tables."""
    if not release.offline:
        raise ContractError("Current attendance qualification requires offline evidence")
    release.verify()
    refs = [release.catalog.artifact_ref(key) for key in release.catalog.to_dict()["artifacts"]]
    if len(refs) != len(_COORDINATES) or {ref.edition.scope for ref in refs} != set(_COORDINATES):
        raise ContractError("Current attendance requires Texas, region and district exactly once")
    grid = json.loads(_layout(str(_YEAR)))
    columns = _columns(grid)
    intake = store.verify_artifact(_DECEMBER_19_INTAKE).read_bytes()
    projections = _project(store, json.loads(intake, object_pairs_hook=_unique_object), grid, columns)
    _check_controls(projections, _DECEMBER_19_INTAKE)
    for ref in refs:
        edition = ref.edition
        scope = edition.scope
        projection = projections[scope]
        records = store.verify_record_closure([ref.processing_id])
        processing = records[ref.processing_id]
        embedded = json.loads(release.catalog.edition_metadata_bytes(edition.identity))["provenance"]
        recipe = processing["parameters"]["recipe"]
        intakes = [record["artifact"]["sha256"] for record in records.values() if record["dataset"] == _INPUT]
        if (edition.dataset != DATASET or edition.edition != str(_YEAR) or edition.table != _table_name(scope)
                or EditionKey.source_revision(_hashes(store, projection)) != edition.revision_sha256
                or records != embedded or not projection.roots <= records.keys()
                or intakes != [_DECEMBER_19_INTAKE] or recipe != {
                    "operation": "named_attendance_chronic_rates_2026", "intake_sha256": _DECEMBER_19_INTAKE,
                    "layout_sha256": _CURRENT_LAYOUT_SHA256, "scope": scope, "measurement_school_year": _YEAR}
                or processing["processor"] != __name__
                or processing["code_version"] != ref.contract["producer"]["code_sha256"]
                or processing["parameters"]["toolchain"] != ref.contract["producer"]["toolchain"]
                or ref.contract["column_support"] != _support(columns)):
            raise ContractError("Current attendance revision or processing lineage differs")
        metadata = release.catalog.metadata(DATASET, edition=edition)
        references = {item.reference_id: item for item in metadata.references}
        for name, expected in (("report_layout", _CURRENT_LAYOUT_SHA256), ("glossary", grid["glossary_sha256"])):
            reference = references.get(name)
            if (reference is None or reference.reviewed_sha256 != expected or len(reference.provenance_ids) != 1
                    or reference.provenance_ids[0] not in records
                    or records[reference.provenance_ids[0]]["artifact"]["sha256"] != expected
                    or (name == "glossary" and reference.provenance_ids[0] != grid["glossary_receipt"])):
                raise ContractError("Current attendance definitions differ from the reviewed publisher edition")
        periods = release.catalog._field_periods(edition, tuple(columns))
        expected_table = projection.table
        physical = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
        public = release.table(edition).to_arrow().select(expected_table.column_names).replace_schema_metadata(None)
        if (not physical.equals(expected_table) or not public.equals(expected_table)
                or set(periods) != set(columns) or any(metadata.metrics[field].unit != "percent" for field in columns)
                or any(period.kind != "school_year" or period.end_year != _YEAR for period in periods.values())):
            raise ContractError("Current attendance values, coordinates, units or periods differ")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "period": _YEAR, "rows": {scope: item.table.num_rows for scope, item in projections.items()}}
