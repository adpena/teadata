"""Build and qualify typed historical TAPR district and statewide membership totals."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import io
import json
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from .column_schema import crosswalk_dataset, parse_column_schema, source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DataPeriod, DatasetMetadata, EditionKey, ResolvedDataset, STATEWIDE_SINGLETON_GRAIN
from .identifiers import canonical_source_identifier
from .manifest import BuildRecorder, ContractError, canonical_json, file_identity
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes

if TYPE_CHECKING:
    import pyarrow as pa

_FIELD = "total_membership_count"
_RAW = f"tapr_raw_{_FIELD}"
_STATUS = f"tapr_status_{_FIELD}"
_RECORD = "tapr_source_record"
_DISTRICT = "district_number"
_RAW_DISTRICT = "tapr_raw_district_number"
_TABLE = "student_membership"
_LAYOUT_COLUMN = re.compile(r"^\s*([0-9]+)\s+(\w+)\s+(Numeric|Character)\s+[0-9]+\s+(.+?)\s*$")
_COUNT = re.compile(r"0|[1-9][0-9]*")


@dataclass(frozen=True, slots=True)
class _Selection:
    year: int
    scope: str
    dataset: str
    field: str
    acquisition: str
    header_record: int
    column: int
    row_count: int
    witness: dict[str, str]

    @property
    def target_dataset(self) -> str:
        return f"{self.scope}_tapr_student_membership"

    @property
    def code(self) -> str:
        return "DPETALLC" if self.scope == "district" else "SPETALLC"

    @property
    def period(self) -> DataPeriod:
        return DataPeriod("school_year", self.year - 1, self.year)

    @property
    def key_columns(self) -> list[str]:
        return [_DISTRICT] if self.scope == "district" else []


@dataclass(frozen=True, slots=True)
class _Fact:
    record: int
    literal: str
    district_literal: str | None


@lru_cache(maxsize=1)
def _review() -> tuple[str, tuple[_Selection, ...], str | None]:
    document = json.loads(files("teadata").joinpath("reference_cases/tapr_membership_history.json").read_bytes())
    return document["source_manifest"], tuple(_Selection(**row) for row in document["editions"]), document.get("qualified_manifest")


def reviewed_membership_projection(pin: str) -> bool:
    return pin == _review()[2]


def _selection_for(edition: EditionKey) -> _Selection | None:
    if edition.table != _TABLE:
        return None
    return next((selection for selection in _review()[1] if
                 (edition.scope, edition.edition, edition.dataset) ==
                 (selection.scope, str(selection.year), selection.target_dataset)), None)


def is_historical_membership_projection(edition: EditionKey) -> bool:
    return _selection_for(edition) is not None


def _column_support(selection: _Selection) -> dict:
    return {"fields": {_FIELD: {"raw": _RAW, "status": _STATUS}},
            "context": [_RECORD, *([_RAW_DISTRICT] if selection.key_columns else [])]}


def membership_export_contract(release: DataRelease, artifact: ArtifactRef) -> dict[str, str]:
    key = artifact.edition
    selection = _selection_for(key)
    if selection is None:
        raise ContractError("Original membership headers require a reviewed scope and edition")
    acquisitions = release.catalog.acquisitions(key.dataset, edition=key)
    headers = release.catalog.header_records(key.dataset, edition_key=key)
    expected = {_FIELD: selection.code}
    aliases = {_FIELD: _RAW}
    if selection.key_columns:
        expected[_DISTRICT] = "DISTRICT"
        aliases[_DISTRICT] = _RAW_DISTRICT
    _require([record["record_id"] for record in acquisitions] == [selection.acquisition]
             and {row["field"]: row["code"] for row in headers} == expected
             and artifact.contract["key_columns"] == selection.key_columns
             and artifact.contract.get("column_support") == _column_support(selection)
             and set(artifact.public_columns) == set(expected), "Membership original headers or raw aliases differ from the reviewed contract")
    return aliases


def membership_witness_roots() -> list[str]:
    return sorted({root for selection in _review()[1] for root in selection.witness.values()})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _district(raw: str) -> str:
    identifier = canonical_source_identifier(raw, width=6)
    if identifier is None or identifier == "'000000":
        raise ContractError("Historical TAPR membership contains an invalid district identity")
    return identifier.removeprefix("'")


def _read_csv(path: Path, header_record: int = 1) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        for _ in range(header_record - 1):
            next(reader, None)
        header = next(reader, [])
        body = list(reader)
    _require(bool(body) and len(set(header)) == len(header) and all(len(row) == len(header) for row in body),
             "Historical membership CSV must have unique headings and nonempty, complete rows")
    return header, body


def _publisher_rows(path: Path, selection: _Selection) -> tuple[list[str], dict[str, _Fact]]:
    header, body = _read_csv(path, selection.header_record)
    _require(selection.code in header and header.index(selection.code) + 1 == selection.column
             and len(body) == selection.row_count, "TAPR membership source column or roster differs from the reviewed edition")
    district_column = header.index("DISTRICT") if selection.key_columns else None
    facts = {}
    for ordinal, row in enumerate(body, selection.header_record + 1):
        district = row[district_column] if district_column is not None else None
        key = _district(district) if district is not None else ""
        literal = row[selection.column - 1]
        _require(key not in facts and _COUNT.fullmatch(literal) is not None,
                 f"Invalid or duplicate TAPR membership observation at source record {ordinal}")
        facts[key] = _Fact(ordinal, literal, district)
    return header, facts


def _retain(store: ProvenanceStore, sources: Sequence[ProvenanceStore], receipt: str) -> dict:
    for source in sources:
        try:
            record = source.read_record(receipt)
        except FileNotFoundError:
            continue
        store.copy_record_from(source, receipt)
        return record
    raise ContractError(f"Missing historical membership evidence receipt {receipt}")


def _input(store: ProvenanceStore, receipt: str, year: int) -> Path:
    record = store.read_record(receipt)
    _require(record["kind"] == "acquisition" and record["method"] == "download"
             and record["resolved_year"] == year, "Membership evidence is not the original download for the selected year")
    return store.verify_artifact(record["artifact"]["sha256"])


def _witness(store: ProvenanceStore, selection: _Selection) -> dict[str, str]:
    if (report := selection.witness.get("report")) is not None:
        source = _input(store, report, selection.year)
        rows = _Rows(source.read_text(encoding="cp1252")).rows
        _require(rows[:3] == [["", "Texas Education Agency", ""],
                             [f"{selection.year - 1}-{selection.year % 100:02d} Student Information"], ["State"]]
                 and rows[4:6] == [["", "Membership", "Enrollment"],
                                    ["Student Information", "Count", "Percent", "Count", "Percent"]],
                 "Named TAPR report year, state scope, or membership columns differ")
        counts = [row[1].replace(",", "") for row in rows if len(row) == 5 and row[0] == "Total Students"]
        _require(len(counts) == 1 and _COUNT.fullmatch(counts[0]) is not None,
                 "Named Texas Student Information report must contain one exact membership total")
        return {"": counts[0]}

    district = selection.scope == "district"
    snapshot_scope = "district" if district else "analyze"
    layout = _input(store, selection.witness["layout"], selection.year).read_text(encoding="cp1252")
    columns = [match.groups() for line in layout.splitlines() if (match := _LAYOUT_COLUMN.fullmatch(line))]
    header, body = _read_csv(_input(store, selection.witness["data"], selection.year))
    size = re.search(r"Records in file:\s*([0-9,]+)", layout)
    _require(re.match(rf"\s*Dataset\s*:\s*{snapshot_scope.upper()}\b", layout) is not None and size is not None
             and len(body) == int(size.group(1).replace(",", ""))
             and [int(column[0]) for column in columns] == list(range(1, len(header) + 1))
             and [column[1] for column in columns] == header
             and [(kind, label) for _, code, kind, label in columns if code == "DPETALLC"] == [("Numeric", "TOTAL STUDENTS")],
             "Snapshot membership data does not match its publisher layout")
    position = header.index("DPETALLC")
    if district:
        key_position = header.index("DISTRICT")
        result = {_district(row[key_position]): row[position] for row in body}
        _require(len(result) == len(body), "Snapshot membership must contain one row per district")
        return result
    positions = [header.index(key) for key in ("CATEGORY", "SUBCAT") if key in header]
    controls = [row[position] for row in body if positions and
                all(row[index] == "State Total (incl Charters)" for index in positions)]
    _require(len(controls) == 1, "Snapshot must have one direct Texas membership total")
    return {"": controls[0]}


def _arrow(facts: dict[str, _Fact], district: bool) -> pa.Table:
    import pyarrow as pa

    values = {
        _FIELD: pa.array([int(fact.literal) for fact in facts.values()], type=pa.int64()),
        _RAW: pa.array([fact.literal for fact in facts.values()], type=pa.string()),
        _STATUS: pa.array(["observed"] * len(facts), type=pa.string()),
        _RECORD: pa.array([fact.record for fact in facts.values()], type=pa.int64()),
    }
    if district:
        values[_DISTRICT] = pa.array(list(facts), type=pa.string())
        values[_RAW_DISTRICT] = pa.array([fact.district_literal for fact in facts.values()], type=pa.string())
    return pa.table(values)


def _code_mapping(parent: DataRelease, key: EditionKey, selection: _Selection) -> dict:
    catalog = parent.table(key).release.catalog
    view = catalog._edition_view(key.identity) if getattr(catalog, "_v4", False) else catalog
    schema_id = view._edition_entries[key.identity]["column_schema_sha256"]
    original = parse_column_schema(view.column_schema_bytes(schema_id))
    [table] = [item for item in crosswalk_dataset(original, key.dataset, key.edition)["tables"] if item["table"] == key.table]
    [field] = [item for item in table["fields"] if (item["field"], item["code"]) == (selection.field, selection.code)]
    return field


def _prepare(parent: DataRelease, selection: _Selection, sources: Sequence[ProvenanceStore],
             stage: Path, store: ProvenanceStore) -> tuple[dict, pa.Table, dict, list[str], str]:
    series = parent.series(selection.dataset, selection.field, scope=selection.scope, years=(selection.year,))
    [source] = series.provenance()["sources"]
    provenance = source["provenance"]
    [acquisition] = provenance["edition_acquisitions"]
    _require(acquisition["record_id"] == selection.acquisition, "TAPR membership source differs from the reviewed acquisition")
    _retain(store, sources, selection.acquisition)
    raw_path = _input(store, selection.acquisition, selection.year)
    digest = raw_path.name
    _require(digest == acquisition["artifact_sha256"], "Historical TAPR membership acquisition hash differs")
    header, facts = _publisher_rows(raw_path, selection)
    upstream = provenance["artifact"]
    record = _retain(store, sources, upstream["processing_receipt"])
    _require(record["kind"] == "processing" and any(value["sha256"] == upstream["sha256"] for value in record["outputs"].values()),
             "TAPR membership input leaf is missing its processing lineage")
    original = series.to_arrow()
    keys = [_district(value) for value in original[_DISTRICT].to_pylist()] if selection.key_columns else [""]
    expected = dict(zip(keys, map(str, original[selection.field].to_pylist()), strict=True))
    _require(len(expected) == original.num_rows and expected == {key: fact.literal for key, fact in facts.items()},
             "TAPR membership source leaf differs from the original publisher counts")

    key = EditionKey.from_dict(provenance["edition"])
    field = _code_mapping(parent, key, selection)
    period = selection.period.to_dict()
    definition = field.get("publisher_description")
    kind = field.get("publisher_type")
    headers: list[dict[str, Any]] = [{"code": selection.code, "label": field["label"], "field": _FIELD, "disposition": "fact",
                "publisher_type": kind if definition and kind else None,
                "publisher_description": definition if definition and kind else None,
                "dictionary_status": "documented" if definition and kind else "not_documented"}]
    if selection.key_columns:
        headers.insert(0, {"code": "DISTRICT", "label": header[header.index("DISTRICT")], "field": _DISTRICT,
                           "disposition": "identity", "dictionary_status": "not_applicable",
                           "publisher_type": None, "publisher_description": None})
    for position, item in enumerate(headers, 1):
        item["position"] = position
    dataset = selection.target_dataset
    mapping = stage / f"{selection.scope}-{selection.year}-membership.json"
    mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
        "dataset": dataset, "edition": str(selection.year), "source_only": True, "tables": [{
            "table": _TABLE, "metric_period": period, "fields": headers, "input_sha256": digest,
            "source_schema_sha256": source_schema_fingerprint([item["label"] for item in headers],
                                                              [item["code"] for item in headers]),
        }],
    }]}) + "\n", encoding="utf-8")
    mapping_id = store.record_acquisition(mapping, ResolvedDataset(
        f"reference:{dataset}:membership_projection", "reference", selection.year, selection.year, "",
        DatasetMetadata(title="Typed TAPR all-student membership projection")))
    metadata = provenance["source"]
    roles = {"data_dictionary", "glossary", "methodology", "masking_methodology"}
    references = [reference for reference in metadata["references"] if reference.get("url") and
                  (reference["role"] in roles or reference["reference_id"] == "state_student_report")]
    for reference in references:
        for identifier in reference["provenance_ids"]:
            _retain(store, sources, identifier)
    for receipt in selection.witness.values():
        _retain(store, sources, receipt)
    references.append({"reference_id": "membership_projection", "title": "TAPR membership projection", "role": "schema",
                       "path": mapping.name, "reviewed_sha256": file_identity(mapping)["sha256"], "provenance_ids": [mapping_id]})
    source_config = {
        "path": f"provenance/objects/{digest}", "reader": {"encoding": "cp1252", "profiles": {"source": {"column_schema": mapping.name}}},
        "metadata": {"title": metadata["title"], "version": str(selection.year), "source_url": metadata["url"],
                     "download_url": metadata["download_url"], "publisher": metadata["publisher"],
                     "notes": metadata["notes"], "period": period, "identifiers": selection.key_columns, "references": references,
                     "metrics": {_FIELD: {"field": _FIELD, "period": period, "unit": "count"}}},
    }
    recipe = {"operation": "typed_tapr_all_student_membership", "source_manifest": parent.manifest_sha256,
              "input_leaf": upstream["sha256"], "input_processing_receipt": upstream["processing_receipt"],
              "publisher_csv_header_row": selection.header_record,
              "publisher_csv_columns": {item["field"]: header.index(item["code"]) + 1 for item in headers}}
    closure = list(dict.fromkeys([selection.acquisition, upstream["processing_receipt"], *selection.witness.values(),
                                  *(receipt for reference in references for receipt in reference["provenance_ids"])]))
    return source_config, _arrow(facts, bool(selection.key_columns)), recipe, closure, digest


def materialize_tapr_membership_history(parent: DataRelease, *, sources: Sequence[ProvenanceStore], output: Path) -> Path:
    """Materialize only the reviewed count fields from exact retained sources, offline."""
    from .analytical import write_leaf_artifact

    source_pin, selections, _ = _review()
    _require(parent.offline and parent.manifest_sha256 == source_pin, "Select the reviewed offline TAPR source composition")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".tapr-membership-", dir=output.parent) as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        config: dict[str, Any] = {"data_sources": {}}
        prepared = []
        for selection in selections:
            source, table, recipe, closure, digest = _prepare(parent, selection, sources, stage, store)
            config["data_sources"].setdefault(selection.target_dataset, {})[str(selection.year)] = source
            prepared.append((selection, table, recipe, closure, digest))
        cfg_file = stage / "inputs.json"
        cfg_file.write_text(canonical_json(config) + "\n", encoding="utf-8")
        cfg = load_config_bytes(cfg_file.read_bytes(), path=cfg_file)
        recorder = BuildRecorder(cfg, store)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        for selection, table, recipe, closure, digest in prepared:
            dataset = selection.target_dataset
            source = cfg.resolve_dataset(dataset, selection.year, exact=True, reader_profile="source")
            key = EditionKey(dataset, str(selection.year), EditionKey.source_revision((digest,)), selection.scope, _TABLE,
                             "one original publisher row per district_number" if selection.key_columns else STATEWIDE_SINGLETON_GRAIN)
            declaration = recorder.leaf_contract(
                key, source, native_schema=table.schema.serialize().to_pybytes(), columns=table.column_names,
                key_columns=selection.key_columns, rows=table.num_rows, inputs=[digest], recipe=recipe, toolchain=toolchain,
                column_support=_column_support(selection))
            encoded = canonical_json(declaration)
            leaf = stage / f"{sha256(encoded.encode()).hexdigest()}.parquet"
            artifact = write_leaf_artifact(leaf, table.to_batches(), contract=declaration, batch_bytes=8 * 1024**2)
            processing = store.record_processing(
                dataset=dataset, inputs=closure, outputs={"leaf": leaf}, processor=__name__, code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation={"rows": table.num_rows, "observed": table.num_rows})
            reference = ArtifactRef(key, artifact["sha256"], artifact["size_bytes"], leaf.name, encoded, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[reference], acquisition_ids=[selection.acquisition])
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        qualify_tapr_membership_history(release, store, require_registered=False)
        _install_candidate(stage, output)
    return output / "release.json"


def qualify_tapr_membership_history(release: DataRelease, store: ProvenanceStore, *,
                                    require_registered: bool = True) -> dict[str, Any]:
    """Replay both publisher series and the qualified query and export columns."""
    _, selections, registered = _review()
    _require(release.offline and (not require_registered or release.manifest_sha256 == registered),
             "Select the registered offline historical TAPR membership manifest")
    release.verify()
    editions = release.catalog.editions(include_metadata=False)
    _require({(row["dataset"], row["edition"], row["scope"], row["table"]) for row in editions} ==
             {(selection.target_dataset, str(selection.year), selection.scope, _TABLE) for selection in selections},
             "TAPR historical membership child differs from the reviewed district and state editions")
    counts = {"district": 0, "state": 0}
    for selection in selections:
        dataset = selection.target_dataset
        series = release.series(dataset, _FIELD, scope=selection.scope, years=(selection.year,))
        [source] = series.provenance()["sources"]
        provenance = source["provenance"]
        [acquisition] = provenance["edition_acquisitions"]
        [column] = [item for header in provenance["columns"] for item in header["fields"] if item["selected"]]
        _require(acquisition["record_id"] == selection.acquisition and
                 (column["code"], column["unit"], column["period"]) == (selection.code, "count", selection.period.to_dict()),
                 "Historical TAPR membership code, acquisition, unit, or measurement period differs")
        processing = store.verify_record_closure([provenance["artifact"]["processing_receipt"]])
        _require(set(selection.witness.values()) <= set(processing), "Membership leaf does not retain the independent publisher evidence")
        _, facts = _publisher_rows(_input(store, selection.acquisition, selection.year), selection)
        _require({key: fact.literal for key, fact in facts.items()} == _witness(store, selection),
                 f"TAPR and independent TEA membership observations differ for {selection.scope} {selection.year}")
        expected = _arrow(facts, bool(selection.key_columns))
        actual = series.to_arrow()
        _require(actual.select(expected.column_names).sort_by(_RECORD).equals(expected.sort_by(_RECORD)),
                 "Historical TAPR query differs from its literal count, source row, or observed status")
        output = io.BytesIO()
        release.observations(dataset, _FIELD, school_year=selection.year, scope=selection.scope).to_csv(output, restore_original_headers=True)
        reader = csv.DictReader(io.StringIO(output.getvalue().decode("utf-8"), newline=""))
        exported = list(reader)
        _require(reader.fieldnames is not None and selection.code in reader.fieldnames and len(exported) == len(facts)
                 and {row.get("DISTRICT"): row[selection.code] for row in exported}
                 == {fact.district_literal: fact.literal for fact in facts.values()},
                 "Historical TAPR original-header CSV did not preserve the reviewed count and source coordinate")
        counts[selection.scope] += len(facts)
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, "build_id": release.build_id,
            "qualification_scope": "Historical district and Texas TAPR all-student membership counts",
            "editions": len(selections), "observations": counts, "independent_publisher_witnesses": len(selections),
            "original_header_csv": True}
