"""Release the 2024–25 measured rate row from the named 2025–26 district report."""
from __future__ import annotations

from functools import cache
from hashlib import sha256
from importlib.metadata import version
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
from .attendance_chronic import DATASET, _LEGEND, _percent, definition, read_attendance_report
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


def _local_rate(raw: bytes, district: str, region: str) -> tuple[list[str], int, tuple[str, str] | None]:
    rows = _Rows(raw.decode("latin-1")).rows
    _require(["2025-26 Attendance, Graduation, and Dropout Rates"] in rows
             and any(len(row) == 1 and f"({district})" in row[0] for row in rows),
             "Named attendance source has a different district or edition")
    headings = [index for index, row in enumerate(rows) if row == ["Attendance Rate"]]
    absences = [index for index, row in enumerate(rows) if row == [_NO_DATA]]
    if absences:
        _require(len(absences) == 1 and not headings, "Conflicting district absence and attendance observations")
        return [_NO_DATA] * len(_grid()["populations"]), absences[0] + 1, None
    flattened = " ".join(" ".join(row) for row in rows)
    _require(len(headings) == 1 and all(rule in flattened for rule in _LEGEND),
             "Attendance row or suppression legend is incomplete")
    section, = headings
    header = next((row for row in reversed(rows[:section]) if row and row[0] == ""), [])
    expected = ("", "State", f"Region {region}", "District", *_grid()["population_headers"], "G/T")
    compact = tuple(value.replace(" ", "") for value in expected)
    _require(tuple(value.replace(" ", "") for value in header) == compact, "Attendance columns or geography differ")
    periods = [(index, row) for index, row in enumerate(rows[section + 1:], section + 1) if row][:2]
    _require([row[0] for _, row in periods] == ["2025-26", "2024-25"]
             and all(len(row) == len(header) for _, row in periods), "Attendance measurement rows differ")
    index, row = periods[1]
    return row[3:-1], index + 1, (row[1], row[2])


def _fields() -> tuple[str, ...]:
    return tuple(f"attendance_{group}_percent" for group in _grid()["populations"])


def _support() -> dict[str, Any]:
    return {"fields": {field: {"raw": "attendance_raw_" + field, "status": "attendance_status_" + field,
            "auxiliary": ["attendance_row_" + field, "attendance_column_" + field]} for field in _fields()},
            "context": ["attendance_report_receipt", "attendance_report_sha256"]}


def _table(store: ProvenanceStore, intake: dict[str, Any]) -> pa.Table:
    _require(intake.get("schema_version") == 1 and set(intake) ==
             {"schema_version", "rosters", "reports", "witnesses", "regions", "state"}, "Unrecognized attendance intake")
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
    state = read_attendance_report(state_raw, scope="state", identifier="S",
                                   url=state_record["requested_url"])[_YEAR][region_fields[1]]
    benchmarks = {str(row[region_fields[0]]).zfill(2): (state, row[region_fields[1]]) for row in regional_rows}
    grid = _grid()
    population_fields = _fields()
    rows = []
    for district, region in sorted(roster.items()):
        receipt = reports[district]
        controls = {**_CONTROLS, "_program": "perfrept.perfmast.sas", "lev": "D", "id": district,
                    "prgopt": "reports/tapr/attendgrad.sas"}
        raw = _publisher(store, receipt, controls)
        tokens, source_row, benchmark = _local_rate(raw, district, region)
        if benchmark is not None:
            _require(benchmarks.get(region) == benchmark, "Prior published Texas or ESC benchmark disagrees")
        if district in intake["witnesses"]:
            witness = store.read_record(intake["witnesses"][district])
            location = urlsplit(witness["requested_url"] or "")
            expected = {"_service": "marykay", "_program": "perfrept.perfmast.sas", "lev": "D",
                        "id": district, "prgopt": "reports/tapr/attendgrad.sas", "ccyy": "2025"}
            query = parse_qsl(location.query, keep_blank_values=True)
            _require(witness["kind"] == "acquisition" and witness["method"] == "download"
                     and witness["requested_url"] == witness["resolved_url"]
                     and location._replace(query="").geturl() == _BROKER
                     and len(query) == len(expected) and dict(query) == expected
                     and witness["parameters"].get("http_status") == 200,
                     "Independent district witness has an unbound publisher request")
            witness_raw = store.verify_artifact(witness["artifact"]["sha256"]).read_bytes()
            older = _Rows(witness_raw.decode("latin-1")).rows
            _require(["2024-25 Attendance, Graduation, and Dropout Rates"] in older
                     and any(len(row) == 1 and f"({district})" in row[0] for row in older),
                     "Prior district witness identifies a different district or report")
            if benchmark is None:
                _require([_NO_DATA] in older, "Prior district absence witness disagrees")
            else:
                prior = read_attendance_report(witness_raw, scope="district", identifier=district,
                                               url=witness["requested_url"])[_YEAR]
                _require(tokens == [prior["attendance_raw_" + field] for field in population_fields],
                         "Prior district report tokens differ")
        row: dict[str, Any] = {"district_number": district, "attendance_report_receipt": receipt,
                               "attendance_report_sha256": sha256(raw).hexdigest()}
        for offset, (field, token) in enumerate(zip(population_fields, tokens, strict=True), 4):
            value, status = (None, "missing") if benchmark is None else _percent(token, grid)
            row.update({field: value, "attendance_status_" + field: status,
                        "attendance_raw_" + field: token, "attendance_row_" + field: source_row,
                        "attendance_column_" + field: None if benchmark is None else offset})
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
    table = _table(store, selected)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".named-district-attendance-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        target = ProvenanceStore(stage / "provenance")
        report_receipts = tuple(value for _, value in sorted(selected["reports"].items()))
        glossary = _grid()["glossary_receipt"]
        _require(store.read_record(glossary)["artifact"]["sha256"] == _grid()["glossary_sha256"],
                 "District attendance glossary differs from reviewed bytes")
        roots = {*report_receipts, *selected["rosters"].values(), *selected["witnesses"].values(),
                 selected["regions"], selected["state"], glossary}
        for receipt in sorted(roots):
            target.copy_record_from(store, receipt)
        hashes = [target.read_record(receipt)["artifact"]["sha256"] for receipt in report_receipts]
        fields = ("district_number", *_fields())
        labels = ["District number in report title", "District", *_grid()["population_headers"]]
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
            "title": "TPRS District Attendance Rate (2024–25)", "version": _EDITION,
            "publisher": "Texas Education Agency", "source_url": "https://rptsvr1.tea.texas.gov/perfreport/tprs/tprs_srch.html",
            "period": {"kind": "unknown"}, "identifiers": ["district_number"], "notes": _NOTES,
            "metrics": {field: {"field": field, "unit": "percent"} for field in _fields()},
            "references": [
                {"reference_id": "schema", "role": "schema", "status": "available", "title": "District rate column crosswalk",
                 "path": schema.name, "reviewed_sha256": sha256(schema.read_bytes()).hexdigest(), "provenance_ids": [schema_id]},
                {"reference_id": "glossary", "role": "glossary", "status": "available", "title": "TPRS glossary, attendance",
                 "url": target.read_record(glossary)["requested_url"], "reviewed_sha256": _grid()["glossary_sha256"],
                 "provenance_ids": [glossary]},
            ],
        }
        cfg = load_config_bytes(canonical_json({"data_sources": {DATASET: {2026: {
            "path": f"provenance/objects/{hashes[0]}", "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": schema.name}}},
        }}}}).encode(), path=stage / "source-config.json")
        source = cfg.resolve_dataset(DATASET, 2026, exact=True, reader_profile="source")
        recorder = BuildRecorder(cfg, target)
        key = EditionKey(DATASET, _EDITION, EditionKey.source_revision(tuple(hashes)), "district", _TABLE, _GRAIN)
        recipe = {"operation": "named_district_rate_overlap", "measurement_school_year": _YEAR,
                  "intake_sha256": intake_sha256, "scope": "district"}
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
            columns=table.column_names, key_columns=["district_number"], rows=table.num_rows, inputs=hashes,
            recipe=recipe, toolchain=toolchain, column_support=_support())
        serialized = canonical_json(contract)
        leaf = stage / (sha256(serialized.encode()).hexdigest() + ".parquet")
        physical = write_leaf_artifact(leaf, table.to_batches(), contract=contract, batch_bytes=2**20)
        receipt = target.record_processing(dataset=DATASET, inputs=[*sorted(roots), schema_id, intake_id],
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
    metadata_bytes = release.catalog.edition_metadata_bytes(ref.edition.identity)
    embedded = json.loads(metadata_bytes)["provenance"]
    _require(processing.get("processor") == __name__
             and processing["code_version"] == ref.contract["producer"]["code_sha256"]
             and processing["parameters"]["toolchain"] == ref.contract["producer"]["toolchain"]
             and records == embedded and ref.contract["column_support"] == _support()
             and processing["parameters"]["recipe"]["intake_sha256"] == document["artifact"]["sha256"],
             "District attendance release provenance or field support differs")
    original = json.loads(store.verify_artifact(document["artifact"]["sha256"]).read_bytes())
    original_roots = {*original["reports"].values(), *original["rosters"].values(),
                      *original["witnesses"].values(), original["state"], original["regions"],
                      _grid()["glossary_receipt"]}
    _require(original_roots <= records.keys()
             and records[_grid()["glossary_receipt"]]["artifact"]["sha256"] == _grid()["glossary_sha256"],
             "District attendance release omits original scientific evidence")
    expected = _table(store, original)
    actual = release.table(ref.edition).to_arrow().select(expected.column_names).replace_schema_metadata(None)
    raw_leaf = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
    periods = release.catalog._field_periods(ref.edition, _fields())
    metadata = release.catalog.metadata(DATASET, edition=ref.edition)
    _require(actual.equals(expected) and raw_leaf.equals(expected)
             and all(metadata.metrics[field].unit == "percent" for field in _fields())
             and all(period.kind == "school_year" and period.end_year == _YEAR for period in periods.values()), "District rate tokens, source coordinates or measurement year differ")
    return {"status": "PASS_REVIEWED_NATIVE", "scope": "district", "period": _YEAR,
            "roster_count": actual.num_rows, "manifest_sha256": release.manifest_sha256}
