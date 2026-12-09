"""Extend the reviewed early TAPR membership projection with published rates."""

from __future__ import annotations

import csv

from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO, StringIO
from pathlib import Path
import platform
import re
from shutil import which
from subprocess import check_output
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .analytical import write_leaf_artifact
from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DatasetMetadata, EditionKey, ReferenceDocument, ResolvedDataset
from .manifest import BuildRecorder, ContractError, canonical_json, file_identity
from .native_tapr_membership_history import _ECONOMIC_PERCENT, _PERCENT, _read_csv
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes


REVIEWED_MANIFEST = "3eed2c6ab0eb7acd758e3e1aff985a5aa46de9932230e25ec033fae80613a258"
EARLY_MEMBERSHIP_PARENT = "b72ff52775e5dc086ae8d2f7824e2e88c1a3e9d20facdf31ac6c87924f96f840"
_RECORD = "tapr_source_record"
_RAW = f"tapr_raw_{_ECONOMIC_PERCENT}"
_STATUS = f"tapr_status_{_ECONOMIC_PERCENT}"
_ACQUISITIONS = {
    ("state", "2013"): "031f89712b0b15131e95124e132031dd1903f5f2096d7fcfe02c920f285bfbc0",
    ("state", "2014"): "3480e9bc6d5998d3252b340351da86a6ec11a12f6a4f7eadcd43cc8ca62ba9d7",
    ("region", "2013"): "f77b4e2b644a55c8b2f9236693ff9ad2f078551b3c06eca71f333241a9d8f339",
    ("region", "2014"): "e2eb510a11c916f2a2f8f42976fcb93828dd24b8038e292c6fac4d9ec46298b6",
    ("district", "2013"): "2c36446a8aea3b6d52195cb80fe39f1374cad1ca450105a890bea948cc834828",
    ("district", "2014"): "7f37a93b8b05d6a4d4848d7cf94792ad78ee1e93ec662fe5e653e7e9acbb363b",
    ("campus", "2013"): "0cd1de70f95a0b3f7138177fd30036b5ea964d2d1620bbb101434df4ea915f08",
    ("campus", "2014"): "259ba25b2c6011bb37ae5f3160ef14c6056589aca91b0b08c702238902a05004",
}


def early_membership_export_columns(release: DataRelease, artifact: ArtifactRef,
                                    headers: list[dict]) -> dict[str, str] | None:
    """Return original aliases for the expanded early projection."""
    key = artifact.edition
    receipt = _ACQUISITIONS.get((key.scope, key.edition))
    if (receipt is None or key.table != "student_membership"
            or key.dataset != f"{key.scope}_tapr_student_membership" or _ECONOMIC_PERCENT not in artifact.public_columns):
        return None
    suffixes = {
        "total_membership_count": "PETALLC",
        "economically_disadvantaged_membership_count": "PETECOC",
        _ECONOMIC_PERCENT: "PETECOP",
        "special_education_membership_count": "PETSPEC",
    }
    expected = {name: key.scope[0].upper() + suffix for name, suffix in suffixes.items()}
    keys = [] if key.scope == "state" else [f"{key.scope}_number"]
    if keys:
        expected[keys[0]] = key.scope.upper()
    aliases = {name: f"tapr_raw_{name}" for name in expected}
    support = {"fields": {name: {"raw": aliases[name], "status": f"tapr_status_{name}"} for name in suffixes},
               "context": [_RECORD, *(aliases[name] for name in keys)]}
    acquisitions = release.catalog.acquisitions(key.dataset, edition=key)
    if ([item["record_id"] for item in acquisitions] != [receipt]
            or {row["field"]: row["code"] for row in headers} != expected
            or artifact.contract["key_columns"] != keys
            or artifact.contract.get("column_support") != support
            or set(artifact.public_columns) != set(expected)):
        raise ContractError("Early TAPR original headers and raw aliases differ from the publisher crosswalk.")
    return aliases


def _append_publisher_rate(table: pa.Table, header: list[str], rows: list[list[str]], code: str) -> pa.Table:
    if code not in header or table.num_rows != len(rows):
        raise ContractError("Early TAPR percentage source has a different header or roster.")
    records = table[_RECORD].to_pylist()
    if set(records) != set(range(2, len(rows) + 2)):
        raise ContractError("Early TAPR percentage source has missing or repeated publisher row coordinates.")
    column = header.index(code)
    tokens = [rows[record - 2][column] for record in records]
    if any(_PERCENT.fullmatch(token) is None or Decimal(token) > 100 for token in tokens):
        raise ContractError("Early TAPR percentages differ from the reviewed numeric publisher format.")
    return (table.append_column(_ECONOMIC_PERCENT, pa.array(list(map(Decimal, tokens)), type=pa.decimal128(4, 1)))
            .append_column(_RAW, pa.array(tokens, type=pa.string()))
            .append_column(_STATUS, pa.repeat(pa.scalar("observed"), len(tokens))))


def materialize_early_tapr_membership(parent: DataRelease, input_store: ProvenanceStore, output: Path) -> Path:
    """Preserve all eight admitted TAPR editions and add each original economic percentage."""
    if not parent.offline or parent.manifest_sha256 != EARLY_MEMBERSHIP_PARENT:
        raise ContractError("Select the exact offline early TAPR membership parent.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".early-tapr-membership-") as working:
        stage = Path(working)
        store = ProvenanceStore(stage / "provenance")
        configuration: dict = {"data_sources": {}, "value_policies": {}}
        prepared = []
        source_editions = parent.catalog.editions(include_metadata=False)
        for row in source_editions:
            key = EditionKey.from_dict({name: row[name] for name in EditionKey.__dataclass_fields__})
            year = int(key.edition)
            view = parent.table(key)
            provenance = view.provenance().to_dict()
            acquisition, = provenance["edition_acquisitions"]
            current_artifact = provenance["artifact"]
            processing_id = current_artifact["processing_receipt"]
            processing = input_store.read_record(processing_id)
            if (processing["kind"] != "processing" or
                    not any(item["sha256"] == current_artifact["sha256"] for item in processing["outputs"].values())):
                raise ContractError("Early TAPR projection lacks its original processing receipt.")
            store.copy_record_from(input_store, processing_id)
            receipt = acquisition["record_id"]
            digest = acquisition["artifact_sha256"]
            original = store.read_record(receipt)
            if (receipt != _ACQUISITIONS.get((key.scope, key.edition))
                    or (original["method"], original["resolved_year"], original["artifact"]["sha256"]) != ("download", year, digest)):
                raise ContractError("Early TAPR data no longer matches the reviewed raw acquisition.")
            header, rows = _read_csv(store.verify_artifact(digest))
            code = key.scope[0].upper() + "PETECOP"
            fields = view.header_records()
            names = tuple(field["field"] for field in fields if field["disposition"] == "fact")
            table = parent.series(key.dataset, *names, scope=key.scope, years=(year,)).to_arrow().drop(
                ["measurement_school_year"]).replace_schema_metadata(None)
            for field in fields:
                name, source_code = field["field"], field["code"]
                column = header.index(source_code)
                expected = [rows[index - 2][column] for index in table[_RECORD].to_pylist()]
                if table[f"tapr_raw_{name}"].to_pylist() != expected:
                    raise ContractError(f"Early TAPR binding for {source_code} differs from the original CSV.")
            table = _append_publisher_rate(table, header, rows, code)
            mapping_fields: list[dict[str, Any]] = [
                {name: field.get(name) for name in ("code", "label", "field", "disposition",
                                                   "dictionary_status", "publisher_type", "publisher_description")}
                for field in fields
            ]
            mapping_fields.append({"code": code, "label": code, "field": _ECONOMIC_PERCENT, "disposition": "fact",
                                   "dictionary_status": "not_documented", "publisher_type": None, "publisher_description": None})
            mapping_fields.sort(key=lambda field: header.index(field["code"]))
            for position, field in enumerate(mapping_fields, 1):
                field["position"] = position
            metadata = view.source_metadata().to_dict()
            metadata["source_url"] = metadata.pop("url", None)
            metadata["metrics"][_ECONOMIC_PERCENT] = {"field": _ECONOMIC_PERCENT, "unit": "percent",
                                                     "period": metadata["period"]}
            mapping = stage / f"{key.scope}-{year}-membership.json"
            mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
                "dataset": key.dataset, "edition": key.edition, "source_only": True, "tables": [{
                    "table": key.table, "metric_period": metadata["period"], "fields": mapping_fields, "input_sha256": digest,
                    "source_schema_sha256": source_schema_fingerprint([f["label"] for f in mapping_fields],
                                                                      [f["code"] for f in mapping_fields]),
                }],
            }]}) + "\n", encoding="utf-8")
            mapping_id = store.record_acquisition(mapping, ResolvedDataset(
                f"reference:{key.dataset}:published_membership_percentage", "reference", year, year, "",
                DatasetMetadata(title="Early TAPR membership projection with the published economic percentage")))
            metadata["references"] = [ref for ref in metadata["references"] if ref["reference_id"] != "membership_projection"]
            metadata["references"].append({"reference_id": "membership_projection", "role": "schema",
                "title": "Reviewed TAPR publisher columns", "path": mapping.name, "provenance_ids": [mapping_id],
                "reviewed_sha256": file_identity(mapping)["sha256"]})
            for identifier in (pid for ref in metadata["references"] for pid in ref["provenance_ids"]):
                if identifier != mapping_id:
                    store.copy_record_from(input_store, identifier)
            policy = parent.catalog.policy(key.dataset, edition=key).to_dict()
            policy_id = policy.pop("policy_id")
            configuration["value_policies"][policy_id] = policy
            configuration["data_sources"].setdefault(key.dataset, {})[key.edition] = {
                "path": f"provenance/objects/{digest}", "metadata": metadata,
                "reader": {"encoding": "cp1252", "profiles": {"source": {"column_schema": mapping.name}}},
            }
            prepared.append((key, table, tuple(names), tuple(metadata["identifiers"]), receipt, digest,
                             processing_id, mapping_id, header.index(code) + 1))
        cfg_file = stage / "inputs.json"
        cfg_file.write_text(canonical_json(configuration) + "\n", encoding="utf-8")
        cfg = load_config_bytes(cfg_file.read_bytes(), path=cfg_file)
        recorder = BuildRecorder(cfg, store)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        for key, table, names, keys, receipt, digest, upstream, mapping_id, physical_column in prepared:
            source = cfg.resolve_dataset(key.dataset, int(key.edition), exact=True, reader_profile="source")
            support = {"fields": {name: {"raw": f"tapr_raw_{name}", "status": f"tapr_status_{name}"}
                                  for name in (*names, _ECONOMIC_PERCENT)},
                       "context": [_RECORD, *(f"tapr_raw_{name}" for name in keys)]}
            recipe = {"operation": "extend_early_tapr_membership",
                      "parent_manifest": EARLY_MEMBERSHIP_PARENT, "parent_processing_id": upstream,
                      "publisher_csv_header_row": 1, "publisher_csv_percent_column": physical_column}
            contract = recorder.leaf_contract(
                key, source, native_schema=table.schema.serialize().to_pybytes(), columns=table.column_names,
                key_columns=list(keys), rows=table.num_rows, inputs=[digest], recipe=recipe,
                column_support=support, toolchain=toolchain,
            )
            encoded = canonical_json(contract)
            path = stage / (sha256(encoded.encode()).hexdigest() + ".parquet")
            facts = write_leaf_artifact(path, table.to_batches(max_chunksize=4096), contract=contract, batch_bytes=8 * 1024**2)
            receipt_id = store.record_processing(
                dataset=key.dataset, inputs=[upstream, receipt, mapping_id], outputs={"leaf": path},
                processor=__name__, code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": path.stem, "toolchain": toolchain},
                validation={"rows": table.num_rows},
            )
            leaf = ArtifactRef(key, facts["sha256"], facts["size_bytes"], path.name, encoded, receipt_id, "leaf")
            recorder.record_edition(key, source, artifacts=[leaf], acquisition_ids=[receipt])
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        release.verify()
        for key, table, *_ in prepared:
            actual = release.series(key.dataset, _ECONOMIC_PERCENT, scope=key.scope, years=(int(key.edition),)).to_arrow()
            fields = [_RECORD, _ECONOMIC_PERCENT, _RAW, _STATUS]
            if not actual.select(fields).sort_by(_RECORD).equals(table.select(fields).sort_by(_RECORD)):
                raise ContractError("Early TAPR percentage readback differs from the reviewed source tokens.")
        _install_candidate(stage, output)
    return output / "release.json"


_WITNESS_IDS = {"state": None, "region": "13", "district": "227901", "campus": "227901002"}
_WITNESS_LABELS = {"state": "", "region": "REGION 13: AUSTIN", "district": "District Number: 227901",
                   "campus": "Campus Number: 227901002"}


def _named_report(release: DataRelease, key: EditionKey) -> ReferenceDocument:
    refs = [ref for ref in release.table(key).source_metadata().references if ref.reference_id == "named_report"]
    if len(refs) != 1 or len(refs[0].provenance_ids) != 1 or not refs[0].url:
        raise ContractError(f"Missing exact named TAPR publisher report for {key.scope} {key.edition}.")
    return refs[0]


def early_membership_evidence(release: DataRelease) -> list[str]:
    editions = (release.catalog.artifact_ref(source).edition for source in release.catalog.to_dict()["artifacts"])
    return sorted({*_ACQUISITIONS.values(), *(_named_report(release, key).provenance_ids[0] for key in editions)})


def qualify_early_tapr_membership(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    """Replay the original CSVs, predecessor leaves, and separate named publisher PDFs."""
    if not release.offline or release.manifest_sha256 != REVIEWED_MANIFEST:
        raise ContractError("Select the exact offline early TAPR rate release.")
    tool = which("pdftotext")
    if tool is None:
        raise ContractError("Early TAPR membership qualification requires Poppler pdftotext.")
    release.verify()
    keys = [release.catalog.artifact_ref(source).edition for source in release.catalog.to_dict()["artifacts"]]
    if len(keys) != len(_ACQUISITIONS) or {(key.scope, key.edition) for key in keys} != _ACQUISITIONS.keys():
        raise ContractError("The early TAPR release must cover both editions for each reviewed scope.")
    checked = 0
    for key in keys:
        view = release.table(key)
        year = int(key.edition)
        code = key.scope[0].upper() + "PETECOP"
        original = view.provenance().to_dict()
        [acquisition] = original["edition_acquisitions"]
        processing_id = original["artifact"]["processing_receipt"]
        closure = store.verify_record_closure([processing_id])
        processing = closure[processing_id]
        recipe = processing["parameters"]["recipe"]
        upstream = closure[recipe["parent_processing_id"]]
        [previous_file] = upstream["outputs"].values()
        receipt = _ACQUISITIONS[key.scope, key.edition]
        if (acquisition["record_id"] != receipt or recipe["parent_manifest"] != EARLY_MEMBERSHIP_PARENT
                or receipt not in upstream["inputs"] or recipe["parent_processing_id"] not in processing["inputs"]):
            raise ContractError(f"Broken predecessor or publisher CSV lineage for {key.scope} {key.edition}.")
        previous = pq.read_table(store.verify_artifact(previous_file["sha256"])).replace_schema_metadata(None)
        header, rows = _read_csv(store.verify_artifact(acquisition["artifact_sha256"]))
        expected = _append_publisher_rate(previous, header, rows, code).sort_by(_RECORD)
        metadata = view.source_metadata()
        available = metadata.metrics.get(_ECONOMIC_PERCENT)
        if (available is None or available.unit != "percent" or available.period != metadata.period
                or (available.period.start_year, available.period.end_year) != (year - 1, year)
                or recipe["publisher_csv_header_row"] != 1 or recipe["publisher_csv_percent_column"] != header.index(code) + 1
                or release.observation_years(key.dataset, _ECONOMIC_PERCENT, scope=key.scope) != {_ECONOMIC_PERCENT: (2013, 2014)}):
            raise ContractError(f"Wrong school year, unit or CSV column for {key.scope} {key.edition}.")
        actual = view.to_arrow().replace_schema_metadata(None).sort_by(_RECORD)
        if (set(actual.column_names) != set(expected.column_names)
                or not actual.select(expected.column_names).equals(expected, check_metadata=False)):
            raise ContractError(f"Rates or retained observations differ from the originals for {key.scope} {key.edition}.")
        witness = _named_report(release, key)
        identity = _WITNESS_IDS[key.scope]
        reference_ids = {receipt_id for ref in metadata.references for receipt_id in ref.provenance_ids}
        if receipt not in closure or not reference_ids <= closure.keys():
            raise ContractError(f"Publisher and mapping evidence is outside the processing closure for {key.scope} {key.edition}.")
        evidence = closure[witness.provenance_ids[0]]
        if (evidence["kind"] != "acquisition" or evidence["method"] != "download"
                or evidence["requested_url"] != witness.url or evidence["resolved_url"] != witness.url
                or evidence["resolved_year"] != year):
            raise ContractError(f"Named TAPR report provenance differs for {key.scope} {key.edition}.")
        pdf = store.verify_artifact(evidence["artifact"]["sha256"])
        text = check_output([tool, "-layout", str(pdf), "-"], encoding="utf-8", timeout=30)
        heading = f"{year - 1}-{year % 100:02d} {key.scope.title()} Profile"
        pages = [page for page in text.split("\f") if heading in page and _WITNESS_LABELS[key.scope] in page
                 and re.search(r"Student Information\s+Count\s+Percent", page)]
        if len(pages) != 1:
            raise ContractError(f"Named TAPR report lacks a unique local membership grid for {key.scope} {key.edition}.")
        matches = re.findall(r"^\s*Economically Disadvantaged[ \t]+([\d,]+)[ \t]+(\d+\.\d+)%", pages[0], re.MULTILINE)
        identifier = f"{key.scope}_number"
        values = actual.to_pylist()
        controls = [row for row in values if identity is None or row[identifier] == identity]
        if (len(matches) != 1 or len(controls) != 1 or (controls[0]["economically_disadvantaged_membership_count"],
                controls[0][_ECONOMIC_PERCENT]) != (int(matches[0][0].replace(",", "")), Decimal(matches[0][1]))):
            raise ContractError(f"Named TAPR report disagrees with the local count or rate for {key.scope} {key.edition}.")
        buffer = BytesIO()
        series = release.observations(key.dataset, _ECONOMIC_PERCENT, school_year=year, scope=key.scope)
        series.to_csv(buffer, restore_original_headers=True)
        exported = csv.DictReader(StringIO(buffer.getvalue().decode("utf-8"), newline=""))
        key_code = key.scope.upper()
        projected = sorted((row.get(key_code), row.get(code)) for row in exported)
        if projected != sorted((row.get(f"tapr_raw_{identifier}"), row[_RAW]) for row in values):
            raise ContractError(f"Original-header export differs for {key.scope} {key.edition}.")
        checked += actual.num_rows
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, "build_id": release.build_id,
            "editions": len(keys), "published_rates_checked": checked, "independent_publisher_witnesses": len(keys),
            "original_header_csv": True}
