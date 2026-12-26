"""Build and qualify typed historical TAPR membership."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from decimal import Decimal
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
from typing import TYPE_CHECKING, Any, Literal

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
_ECONOMIC_COUNT = "economically_disadvantaged_membership_count"
_ECONOMIC_PERCENT = "economically_disadvantaged_membership_percent"
_ECONOMIC_FIELDS = (_ECONOMIC_COUNT, _ECONOMIC_PERCENT)
_SPECIAL_COUNT = "special_education_membership_count"
_SPECIAL_PERCENT = "special_education_membership_percent"
_SPECIAL_FIELDS = (_SPECIAL_COUNT, _SPECIAL_PERCENT)
_SPECIAL_OPERATION = "typed_tapr_membership_with_economic_disadvantage_and_special_education"
_RAW = f"tapr_raw_{_FIELD}"
_STATUS = f"tapr_status_{_FIELD}"
_RECORD = "tapr_source_record"
_DISTRICT = "district_number"
_CAMPUS = "campus_number"
_RAW_DISTRICT = "tapr_raw_district_number"
_TABLE = "student_membership"
_LAYOUT_COLUMN = re.compile(r"^\s*([0-9]+)\s+(\w+)\s+(Numeric|Character)\s+[0-9]+\s+(.+?)\s*$")
_COUNT = re.compile(r"0|[1-9][0-9]*")
_PERCENT = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9])?")
_CAMPUS_2025_RAW = "9d66d01634c607b8aef24788c45ef71e229513a6b532c76a7387d97ab3318c3e"
_CAMPUS_HISTORY_ORIGINAL = "167645cc0f9936b663702ad8c855977a777e5d4337c6482e36ea0cbdf8085526"
_CAMPUS_HISTORY_EXPANDED = "54b1d1aaeea85d39301c9dab89bf0ef20012c34a8478e59b54e4a17a248518eb"
_CAMPUS_2025_FIELDS = {
    _FIELD: ("CPETALLC", 17, "count"),
    _ECONOMIC_COUNT: ("CPETECOC", 11, "count"),
    _ECONOMIC_PERCENT: ("CPETECOP", 8, "percent"),
    _SPECIAL_COUNT: ("CPETSPEC", 15, "count"),
    _SPECIAL_PERCENT: ("CPETSPEP", 27, "percent"),
}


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
    table: Literal["student_membership", "student_enrollment"] = "student_membership"

    @property
    def target_dataset(self) -> str:
        return f"{self.scope}_tapr_{self.table}"

    @property
    def code(self) -> str:
        return self.scope[0].upper() + "PETALLC"

    @property
    def economic_codes(self) -> tuple[str, str]:
        return self.code[0] + "PETECOC", self.code[0] + "PETECOP"

    @property
    def special_education_codes(self) -> tuple[str, str]:
        return self.code[0] + "PETSPEC", self.code[0] + "PETSPEP"

    @property
    def period(self) -> DataPeriod:
        return DataPeriod("school_year", self.year - 1, self.year)

    @property
    def key_columns(self) -> list[str]:
        return {"district": [_DISTRICT], "campus": [_CAMPUS], "state": [], "region": ["region_number"]}[self.scope]

    def edition_key(self, digest: str) -> EditionKey:
        grain = f"one original publisher row per {self.key_columns[0]}" if self.key_columns else STATEWIDE_SINGLETON_GRAIN
        return EditionKey(self.target_dataset, str(self.year), EditionKey.source_revision((digest,)),
                          self.scope, self.table, grain)


_CAMPUS_2025 = _Selection(
    2025, "campus", "campus_tapr_student_profile", _FIELD,
    "d0289bacac819d4d50839e207f8b0a58381ef8f72050cf4694d4e24599ae4598", 2, 17, 9084,
    {"report": "b7405cf94a0fc80f3b9f5faa44610870acfcc4ff1e18a68d8bddfac08e254176"},
)


@dataclass(frozen=True, slots=True)
class _CampusSource:
    selection: _Selection
    raw_sha256: str
    fields: dict[str, tuple[str, int, str]]
    control_campus: str = ""
    control_values: dict[str, str] | None = None
    report_sha256: str = ""
    report_url: str = ""


_CAMPUS_LATEST = _CampusSource(_CAMPUS_2025, _CAMPUS_2025_RAW, _CAMPUS_2025_FIELDS)


@lru_cache(maxsize=2)
def _campus_history(*, original: bool = False) -> tuple[_CampusSource, ...]:
    path = files("teadata").joinpath("reference_cases/tapr_campus_membership_history.json")
    document = json.loads(path.read_bytes())
    if document["schema_version"] != 1:
        raise ContractError("Unsupported reviewed campus membership history registry")
    result = []
    for row in document["editions"]:
        positions = row["positions"]
        control_values = row["control_values"] if original else row["control_values"] | row.get("program_values", {})
        report = row if original else row | row.get("program_report", {})
        reviewed_fields = {
            field: (code, positions[code], unit)
            for field, (code, _, unit) in _CAMPUS_2025_FIELDS.items() if code in control_values
        }
        witness = {"report": report["report_receipt"]}
        if "report_extraction_receipt" in report:
            witness["extraction"] = report["report_extraction_receipt"]
        if report["report_receipt"] != row["report_receipt"]:
            witness["prior_report"] = row["report_receipt"]
        result.append(_CampusSource(
            _Selection(row["year"], "campus", "campus_tapr_student_profile", _FIELD, row["acquisition"],
                       row["header_record"], positions["CPETALLC"], row["row_count"],
                       witness),
            row["sha256"], reviewed_fields, row["control_campus"], control_values,
            report["report_sha256"], report["report_url"],
        ))
    if tuple(source.selection.year for source in result) != tuple(range(2015, 2025)):
        raise ContractError("Reviewed campus membership history must contain each edition from 2015 through 2024")
    return tuple(result)


def _campus_source(edition: EditionKey, *, original: bool = False) -> _CampusSource | None:
    if (edition.dataset, edition.scope, edition.table) != (_CAMPUS_2025.target_dataset, "campus", _TABLE):
        return None
    if edition.edition == "2025":
        return _CAMPUS_LATEST
    return next((source for source in _campus_history(original=original)
                 if str(source.selection.year) == edition.edition), None)


@dataclass(frozen=True, slots=True)
class _Fact:
    record: int
    literal: str
    district_literal: str | None


@lru_cache(maxsize=1)
def _review() -> tuple[str, tuple[_Selection, ...], str, str, str | None]:
    document = json.loads(files("teadata").joinpath("reference_cases/tapr_membership_history.json").read_bytes())
    return (document["source_manifest"], tuple(_Selection(**row) for row in document["editions"]),
            document["qualified_manifest"], document["qualified_economic_manifest"],
            document.get("qualified_special_education_manifest"))


def reviewed_membership_projection(pin: str) -> bool:
    return pin in _review()[2:]


def _selection_for(edition: EditionKey) -> _Selection | None:
    if edition.table != _TABLE:
        return None
    if (campus := _campus_source(edition)) is not None:
        return campus.selection
    return next((selection for selection in _review()[1] if
                 (edition.scope, edition.edition, edition.dataset) ==
                 (selection.scope, str(selection.year), selection.target_dataset)), None)


def is_historical_membership_projection(edition: EditionKey) -> bool:
    return _selection_for(edition) is not None


def _column_support(selection: _Selection, fields: Sequence[str]) -> dict:
    return _student_support(selection.key_columns, fields)


def _student_support(keys: Sequence[str], fields: Sequence[str]) -> dict:
    return {"fields": {field: {"raw": f"tapr_raw_{field}", "status": f"tapr_status_{field}"} for field in fields},
            "context": [_RECORD, *(f"tapr_raw_{name}" for name in keys)]}


def membership_export_contract(release: DataRelease, artifact: ArtifactRef) -> dict[str, str]:
    key = artifact.edition
    selection = _selection_for(key)
    if selection is None:
        raise ContractError("Original membership headers require a reviewed scope and edition")
    acquisitions = release.catalog.acquisitions(key.dataset, edition=key)
    campus = _campus_source(key, original=release.manifest_sha256 == _CAMPUS_HISTORY_ORIGINAL)
    acquisition_matches = (len(acquisitions) == 1 and _campus_source_matches(acquisitions[0], campus)
                           if campus is not None else
                           [record["record_id"] for record in acquisitions] == [selection.acquisition])
    headers = release.catalog.header_records(key.dataset, edition_key=key)
    expected = ({name: info[0] for name, info in campus.fields.items()} if campus is not None
                else {_FIELD: selection.code})
    if selection.scope != "campus" and _ECONOMIC_COUNT in artifact.public_columns:
        expected.update(zip(_ECONOMIC_FIELDS, selection.economic_codes, strict=True))
    if selection.scope != "campus" and _SPECIAL_COUNT in artifact.public_columns:
        expected.update(zip(_SPECIAL_FIELDS, selection.special_education_codes, strict=True))
    fields = tuple(expected)
    aliases = {field: f"tapr_raw_{field}" for field in fields}
    for key_name in selection.key_columns:
        expected[key_name] = key_name.removesuffix("_number").upper()
        aliases[key_name] = f"tapr_raw_{key_name}"
    header_pairs = [(row["field"], row["code"]) for row in headers]
    if campus is not None:
        publisher_fields = (_CAMPUS, *sorted(campus.fields, key=lambda field: campus.fields[field][1]))
        header_matches = header_pairs == [(field, expected[field]) for field in publisher_fields]
    else:
        header_matches = dict(header_pairs) == expected
    _require(acquisition_matches
             and header_matches
             and artifact.contract["key_columns"] == selection.key_columns
             and artifact.contract.get("column_support") == _column_support(selection, fields)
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


def _publisher_rows(path: Path, selection: _Selection, *, economic: bool, special: bool = False) -> tuple[
    list[str], dict[str, _Fact], dict[str, tuple[str, ...]],
]:
    header, body = _read_csv(path, selection.header_record)
    _require(selection.code in header and header.index(selection.code) + 1 == selection.column
             and len(body) == selection.row_count, "TAPR membership source column or roster differs from the reviewed edition")
    district_column = header.index("DISTRICT") if selection.key_columns else None
    facts = {}
    subgroup = {}
    codes = (*selection.economic_codes, *selection.special_education_codes) if special else (
        selection.economic_codes if economic else ()
    )
    _require(set(codes) <= set(header), "Historical membership is missing published subgroup fields")
    positions = tuple(header.index(code) for code in codes)
    for ordinal, row in enumerate(body, selection.header_record + 1):
        district = row[district_column] if district_column is not None else None
        key = _district(district) if district is not None else ""
        literal = row[selection.column - 1]
        _require(key not in facts and _COUNT.fullmatch(literal) is not None,
                 f"Invalid or duplicate TAPR membership observation at source record {ordinal}")
        facts[key] = _Fact(ordinal, literal, district)
        values = tuple(row[position] for position in positions)
        for count, percent in zip(values[::2], values[1::2], strict=True):
            _require(_COUNT.fullmatch(count) is not None and int(count) <= int(literal)
                     and _PERCENT.fullmatch(percent) is not None and Decimal(percent) <= 100,
                     f"Invalid TAPR subgroup membership observation at source record {ordinal}")
        if values:
            subgroup[key] = values
    return header, facts, subgroup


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


def _witness(
    store: ProvenanceStore, selection: _Selection, subgroup: dict[str, tuple[str, ...]], *, special: bool = False,
) -> dict[str, str]:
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
        tokens = subgroup.get("", ())
        labels = ("Economically Disadvantaged", "Special Education")[:len(tokens) // 2]
        for label, count, percent in zip(labels, tokens[::2], tokens[1::2], strict=True):
            _require(any(len(row) == 5 and row[0] == label
                         and row[1].replace(",", "") == count and row[2].removesuffix("%") == percent for row in rows),
                     "Named Texas report differs from a published subgroup membership count or percentage")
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
    percent_codes = (
        ("DPETECOP", "STUDENTS: % ECONOMICALLY DISADVANTAGED"),
        ("DPETSPEP", "STUDENTS: % SPECIAL EDUCATION"),
    )[:2 if special else int(bool(subgroup))]
    for code, description in percent_codes:
        _require([(kind, label) for _, field, kind, label in columns if field == code] == [("Numeric", description)],
                 "Snapshot dictionary does not identify the published subgroup percentage")
    percent_positions = tuple(header.index(code) for code, _ in percent_codes)

    def subgroup_percent(row: list[str]) -> tuple[Decimal, ...]:
        return tuple(Decimal(row[index]) for index in percent_positions)

    if district:
        key_position = header.index("DISTRICT")
        result = {_district(row[key_position]): row[position] for row in body}
        _require(len(result) == len(body), "Snapshot membership must contain one row per district")
        if percent_positions:
            witness_percent = {_district(row[key_position]): subgroup_percent(row) for row in body}
            _require(witness_percent == {key: tuple(map(Decimal, values[1::2])) for key, values in subgroup.items()},
                     "TAPR and the independent district snapshot subgroup membership percentages differ")
        return result
    positions = [header.index(key) for key in ("CATEGORY", "SUBCAT") if key in header]
    controls = [row for row in body if positions and
                all(row[index] == "State Total (incl Charters)" for index in positions)]
    _require(len(controls) == 1, "Snapshot must have one direct Texas membership total")
    if percent_positions:
        _require(subgroup_percent(controls[0]) == tuple(map(Decimal, subgroup[""][1::2])),
                 "TAPR and the independent Texas snapshot subgroup membership percentages differ")
    return {"": controls[0][position]}


def _arrow(facts: dict[str, _Fact], district: bool, subgroup: dict[str, tuple[str, ...]],
           *, special: bool = False) -> pa.Table:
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
    if subgroup:
        fields = (*_ECONOMIC_FIELDS, *_SPECIAL_FIELDS) if special else _ECONOMIC_FIELDS
        columns = tuple(zip(*(subgroup[key] for key in facts), strict=True))
        for index, (field, tokens) in enumerate(zip(fields, columns, strict=True)):
            if index % 2:
                values[field] = pa.array([Decimal(token) for token in tokens], type=pa.decimal128(4, 1))
            else:
                values[field] = pa.array(list(map(int, tokens)), type=pa.int64())
        for field, tokens in zip(fields, columns, strict=True):
            values[f"tapr_raw_{field}"] = pa.array(tokens, type=pa.string())
            values[f"tapr_status_{field}"] = values[_STATUS]
    return pa.table(values)


def _code_mapping(parent: DataRelease, key: EditionKey, code: str) -> dict:
    catalog = parent.table(key).release.catalog
    view = catalog._edition_view(key.identity) if getattr(catalog, "_v4", False) else catalog
    schema_id = view._edition_entries[key.identity]["column_schema_sha256"]
    original = parse_column_schema(view.column_schema_bytes(schema_id))
    [table] = [item for item in crosswalk_dataset(original, key.dataset, key.edition)["tables"] if item["table"] == key.table]
    [field] = [item for item in table["fields"] if item["code"] == code]
    return field


def _special_crosswalk(selection: _Selection, digest: str, header: list[str]) -> tuple[bytes, dict[str, dict]]:
    if selection.year not in {2024, 2025}:
        return b"", {}
    kind = "state-student" if selection.scope == "state" else "student"
    name = f"schemas/tapr--{selection.year}--{kind}-profile-crosswalk.json"
    payload = files("teadata").joinpath(name).read_bytes()
    crosswalk = crosswalk_dataset(parse_column_schema(payload), selection.dataset, str(selection.year))
    [table] = [item for item in crosswalk["tables"] if item["table"] == "student_profile"]
    fields = {item["code"]: item for item in table["fields"] if item["code"] in selection.special_education_codes}
    _require(table["input_sha256"] == digest and fields.keys() == set(selection.special_education_codes)
             and all(item["position"] == header.index(code) + 1 and item["dictionary_status"] == "documented"
                     for code, item in fields.items()), "TAPR special education crosswalk differs from the original download")
    return payload, fields


def _prepare(parent: DataRelease, selection: _Selection, sources: Sequence[ProvenanceStore],
             stage: Path, store: ProvenanceStore, *, projected_parent: bool,
             special: bool = False) -> tuple[dict, pa.Table, dict, list[str], str]:
    dataset, field_name = (selection.target_dataset, _FIELD) if projected_parent else (selection.dataset, selection.field)
    prior_fields = (field_name, *_ECONOMIC_FIELDS) if special else (field_name,)
    series = parent.series(dataset, *prior_fields, scope=selection.scope, years=(selection.year,))
    [source] = series.provenance()["sources"]
    provenance = source["provenance"]
    [acquisition] = provenance["edition_acquisitions"]
    _require(acquisition["record_id"] == selection.acquisition, "TAPR membership source differs from the reviewed acquisition")
    _retain(store, sources, selection.acquisition)
    raw_path = _input(store, selection.acquisition, selection.year)
    digest = raw_path.name
    _require(digest == acquisition["artifact_sha256"], "Historical TAPR membership acquisition hash differs")
    header, facts, subgroup = _publisher_rows(raw_path, selection, economic=True, special=special)
    upstream = provenance["artifact"]
    record = _retain(store, sources, upstream["processing_receipt"])
    _require(record["kind"] == "processing" and any(value["sha256"] == upstream["sha256"] for value in record["outputs"].values()),
             "TAPR membership input leaf is missing its processing lineage")
    original = series.to_arrow()
    keys = [_district(value) for value in original[_DISTRICT].to_pylist()] if selection.key_columns else [""]
    expected = dict(zip(keys, map(str, original[field_name].to_pylist()), strict=True))
    _require(len(expected) == original.num_rows and expected == {key: fact.literal for key, fact in facts.items()},
             "TAPR membership source leaf differs from the original publisher counts")
    if special:
        old_counts = original[_ECONOMIC_COUNT].to_pylist()
        old_rates = original[_ECONOMIC_PERCENT].to_pylist()
        _require(all((count, rate) == (int(subgroup[key][0]), Decimal(subgroup[key][1]))
                     for key, count, rate in zip(keys, old_counts, old_rates, strict=True)),
                 "The special education expansion changes previously qualified membership values")

    key = EditionKey.from_dict(provenance["edition"])
    field = _code_mapping(parent, key, selection.code)
    period = selection.period.to_dict()
    definition = field.get("publisher_description")
    kind = field.get("publisher_type")
    headers: list[dict[str, Any]] = [{"code": selection.code, "label": field["label"], "field": _FIELD, "disposition": "fact",
                "publisher_type": kind if definition and kind else None,
                "publisher_description": definition if definition and kind else None,
                "dictionary_status": "documented" if definition and kind else "not_documented"}]
    fields = (*_ECONOMIC_FIELDS, *_SPECIAL_FIELDS) if special else _ECONOMIC_FIELDS
    codes = (*selection.economic_codes, *selection.special_education_codes) if special else selection.economic_codes
    dictionary, special_headers = _special_crosswalk(selection, digest, header) if special else (b"", {})
    for name, code in zip(fields, codes, strict=True):
        documented = _code_mapping(parent, key, code) if not projected_parent or (
            special and name in _ECONOMIC_FIELDS
        ) else special_headers.get(code, {})
        description = documented.get("publisher_description")
        headers.append({"code": code, "label": documented.get("label", code), "field": name,
                        "disposition": "fact", "publisher_type": documented.get("publisher_type") if description else None,
                        "publisher_description": description,
                        "dictionary_status": "documented" if description else "not_documented"})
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
        DatasetMetadata(title="Typed TAPR membership projection")))
    metadata = provenance["source"]
    roles = {"data_dictionary", "glossary", "methodology", "masking_methodology"}
    references = [reference for reference in metadata["references"] if reference.get("url") and
                  (reference["role"] in roles or reference["reference_id"] == "state_student_report")]
    for reference in references:
        for identifier in reference["provenance_ids"]:
            _retain(store, sources, identifier)
    for receipt in selection.witness.values():
        _retain(store, sources, receipt)
    if dictionary:
        path = stage / f"{selection.scope}-{selection.year}-membership-dictionary.json"
        path.write_bytes(dictionary)
        dictionary_receipt = store.record_acquisition(path, ResolvedDataset(
            f"reference:{dataset}:membership_dictionary", "reference", selection.year, selection.year, "",
            DatasetMetadata(title="Reviewed TAPR Student Information dictionary crosswalk")))
        references.append({"reference_id": "membership_dictionary", "role": "schema",
                           "title": "Reviewed Student Information dictionary crosswalk", "path": path.name,
                           "reviewed_sha256": sha256(dictionary).hexdigest(), "provenance_ids": [dictionary_receipt]})
    references.append({"reference_id": "membership_projection", "title": "TAPR membership projection", "role": "schema",
                       "path": mapping.name, "reviewed_sha256": file_identity(mapping)["sha256"], "provenance_ids": [mapping_id]})
    source_config = {
        "path": f"provenance/objects/{digest}", "reader": {"encoding": "cp1252", "profiles": {"source": {"column_schema": mapping.name}}},
        "metadata": {"title": metadata["title"], "version": str(selection.year), "source_url": metadata["url"],
                     "download_url": metadata["download_url"], "publisher": metadata["publisher"],
                     "notes": metadata["notes"], "period": period, "identifiers": selection.key_columns, "references": references,
                     "metrics": {name: {"field": name, "period": period,
                                        "unit": "percent" if name.endswith("_percent") else "count"}
                                 for name in (_FIELD, *fields)}},
    }
    recipe = {"operation": "typed_tapr_membership_with_economic_disadvantage", "source_manifest": parent.manifest_sha256,
              "input_leaf": upstream["sha256"], "input_processing_receipt": upstream["processing_receipt"],
              "publisher_csv_header_row": selection.header_record,
              "publisher_csv_columns": {item["field"]: header.index(item["code"]) + 1 for item in headers}}
    if special:
        recipe["operation"] = _SPECIAL_OPERATION
    closure = list(dict.fromkeys([selection.acquisition, upstream["processing_receipt"], *selection.witness.values(),
                                  *(receipt for reference in references for receipt in reference["provenance_ids"])]))
    return source_config, _arrow(facts, bool(selection.key_columns), subgroup, special=special), recipe, closure, digest


def _publish_student_tables(stage: Path, store: ProvenanceStore, config: dict,
                        prepared: Sequence[tuple[_Selection, pa.Table, dict, list[str], str]]) -> Path:
    from .analytical import write_leaf_artifact

    cfg_file = stage / "inputs.json"
    cfg_file.write_text(canonical_json(config) + "\n", encoding="utf-8")
    cfg = load_config_bytes(cfg_file.read_bytes(), path=cfg_file)
    recorder = BuildRecorder(cfg, store)
    toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
    for selection, table, recipe, closure, digest in prepared:
        dataset = selection.target_dataset
        source = cfg.resolve_dataset(dataset, selection.year, exact=True, reader_profile="source")
        key = selection.edition_key(digest)
        metrics = tuple(source.metadata.metrics)
        declaration = recorder.leaf_contract(
            key, source, native_schema=table.schema.serialize().to_pybytes(), columns=table.column_names,
            key_columns=selection.key_columns, rows=table.num_rows, inputs=[digest], recipe=recipe, toolchain=toolchain,
            column_support=_column_support(selection, tuple(field for field in metrics if field in table.column_names)))
        encoded = canonical_json(declaration)
        leaf = stage / f"{sha256(encoded.encode()).hexdigest()}.parquet"
        artifact = write_leaf_artifact(leaf, table.to_batches(), contract=declaration, batch_bytes=8 * 1024**2)
        processing = store.record_processing(
            dataset=dataset, inputs=closure, outputs={"leaf": leaf}, processor=__name__, code_version=recorder.processor_sha256,
            parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
            validation={"rows": table.num_rows, "observed": table.num_rows})
        reference = ArtifactRef(key, artifact["sha256"], artifact["size_bytes"], leaf.name, encoded, processing, "leaf")
        acquisitions = (source.metadata.provenance_ids if selection.scope == "campus" else ()) or (selection.acquisition,)
        recorder.record_edition(key, source, artifacts=[reference], acquisition_ids=acquisitions)
    return publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)


def materialize_tapr_membership_history(parent: DataRelease, *, sources: Sequence[ProvenanceStore], output: Path) -> Path:
    """Materialize reviewed membership fields from exact retained sources, offline."""

    source_pin, selections, registered, economic_pin, _ = _review()
    _require(parent.offline and parent.manifest_sha256 in (source_pin, registered, economic_pin),
             "Select the reviewed offline TAPR source composition or its registered membership projection")
    special = parent.manifest_sha256 == economic_pin
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".tapr-membership-", dir=output.parent) as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        config: dict[str, Any] = {"data_sources": {}}
        prepared = []
        for selection in selections:
            source, table, recipe, closure, digest = _prepare(
                parent, selection, sources, stage, store, projected_parent=parent.manifest_sha256 != source_pin, special=special,
            )
            config["data_sources"].setdefault(selection.target_dataset, {})[str(selection.year)] = source
            prepared.append((selection, table, recipe, closure, digest))
        manifest = _publish_student_tables(stage, store, config, prepared)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        qualify_tapr_membership_history(release, store, require_registered=False, candidate_special=special)
        _install_candidate(stage, output)
    return output / "release.json"


def _campus_rows(store: ProvenanceStore, source: _CampusSource) -> tuple[list[str], pa.Table]:
    import pyarrow as pa

    selection = source.selection
    path = _input(store, selection.acquisition, selection.year)
    _require(path.name == source.raw_sha256, "Select the exact retained statewide campus membership download")
    header, rows = _read_csv(path, selection.header_record)
    labels = header
    if selection.header_record == 2:
        with path.open(encoding="cp1252", newline="") as stream:
            labels = next(csv.reader(stream, strict=True))
    _require(len(labels) == len(header) and len(rows) == selection.row_count and header[0] == "CAMPUS" and
             all(header[position - 1] == code for code, position, _ in source.fields.values()),
             "Campus membership fields or roster differ from the selected publisher report")
    raw_keys = [row[0] for row in rows]
    canonical_keys = [canonical_source_identifier(key, width=9) for key in raw_keys]
    _require(len(set(canonical_keys)) == len(rows) and None not in canonical_keys and "'000000000" not in canonical_keys,
             "Campus membership must have one valid publisher campus identifier per row")
    keys = [key.removeprefix("'") for key in canonical_keys if key is not None]
    arrays = {_CAMPUS: pa.array(keys, type=pa.string()), "tapr_raw_campus_number": pa.array(raw_keys, type=pa.string()),
              _RECORD: pa.array(range(selection.header_record + 1, selection.header_record + len(rows) + 1),
                                type=pa.int64())}
    for field, (_, position, unit) in source.fields.items():
        tokens = [row[position - 1] for row in rows]
        if unit == "count":
            _require(all(_COUNT.fullmatch(token) for token in tokens), f"Invalid campus membership count in {field}")
            arrays[field] = pa.array(list(map(int, tokens)), type=pa.int64())
        else:
            _require(all(_PERCENT.fullmatch(token) and Decimal(token) <= 100 for token in tokens),
                     f"Invalid campus membership percentage in {field}")
            arrays[field] = pa.array(list(map(Decimal, tokens)), type=pa.decimal128(4, 1))
        arrays[f"tapr_raw_{field}"] = pa.array(tokens, type=pa.string())
        arrays[f"tapr_status_{field}"] = pa.repeat(pa.scalar("observed"), len(rows))
    for field in source.fields.keys() & {_ECONOMIC_COUNT, _SPECIAL_COUNT}:
        _require(all(value <= total for value, total in zip(arrays[field].to_pylist(),
                                                             arrays[_FIELD].to_pylist(), strict=True)),
                 f"Campus subgroup count exceeds membership in {field}")
    return labels, pa.table(arrays)


def _campus_source_matches(record: dict, source: _CampusSource) -> bool:
    selection = source.selection
    return (record["method"] == "local_observation" and record["artifact"]["sha256"] == source.raw_sha256
            and record["dataset"] == selection.target_dataset
            and record["source_metadata"].get("version") == str(selection.year)
            and record["parameters"].get("original_publisher_receipt") == selection.acquisition)


def _verify_campus_2025_witness(store: ProvenanceStore, table: pa.Table) -> None:
    import pyarrow.compute as pc

    selection = _CAMPUS_2025
    campus = "227901119"
    receipt = store.read_record(selection.witness["report"])
    url = ("https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas"
           f"&_service=marykay&ccyy={selection.year}&id={campus}&lev=C&prgopt=reports/tapr/student.sas")
    _require(receipt["kind"] == "acquisition" and receipt["method"] == "download"
             and receipt["requested_url"] == receipt["resolved_url"] == url,
             "Campus membership witness does not bind the original named publisher report")
    report = store.verify_artifact(receipt["artifact"]["sha256"])
    rows = _Rows(report.read_text(encoding="cp1252")).rows
    _require(rows[1:3] == [["2024-25 Student Information"],
                           [f"HIGHLAND PARK EL ({campus}) - AUSTIN ISD - TRAVIS COUNTY"]]
             and rows[4:7] == [["", "Membership", "Enrollment"], ["", "Campus", "", "Campus", ""],
                               ["Student Information", "Count", "Percent", "District", "State",
                                "Count", "Percent", "District", "State"]],
             "Campus membership witness has a different edition, campus or reporting grid")
    [observed] = table.filter(pc.call_function("equal", [table[_CAMPUS], campus])).to_pylist()
    for label, count_field, rate_field in (
        ("Total Students", _FIELD, None), ("Economically Disadvantaged", _ECONOMIC_COUNT, _ECONOMIC_PERCENT),
        ("Special Education", _SPECIAL_COUNT, _SPECIAL_PERCENT),
    ):
        [row] = [row for row in rows if len(row) == 9 and row[0] == label]
        _require(observed[f"tapr_raw_{count_field}"] == row[1].replace(",", "")
                 and (rate_field is None or observed[rate_field] == Decimal(row[2].removesuffix("%"))),
                 f"Independent TAPR campus report differs for {label}")
        if count_field == _FIELD:
            _require(row[1] == "648" and row[5] == "649", "Membership and October enrollment witness must remain distinct")


def _campus_edition(source: _CampusSource) -> EditionKey:
    selection = source.selection
    return EditionKey(selection.target_dataset, str(selection.year), EditionKey.source_revision((source.raw_sha256,)),
                         "campus", _TABLE, "one original publisher row per campus_number")


def _historical_campus_report_cells(report: str, source: _CampusSource, *, pdf_extraction: bool) -> dict[str, str]:
    year = source.selection.year
    period = f"{year - 1}-{year % 100:02d}"
    campus = source.control_campus
    if pdf_extraction:
        pages = [page for page in report.split("\f") if "Student Information" in page
                 and "Economically Disadvantaged" in page and campus in page]
        _require(len(pages) == 1 and f"{period} Campus" in pages[0],
                 "Archived TAPR report does not identify the campus and measurement year")
        page = "\n".join(line.strip() for line in pages[0].splitlines())
        patterns = {
            "CPETALLC": r"^Total Students[: ]+([0-9,]+)\s+100\.0%",
            "CPETECOC": r"^Economically Disadvantaged\s+([0-9,]+)\s+[0-9.]+%",
            "CPETECOP": r"^Economically Disadvantaged\s+[0-9,]+\s+([0-9.]+)%",
            "CPETSPEC": r"^Total Students with Disabilities\s+([0-9,]+)\s*$",
        }
        result = {code: matches[0].replace(",", "") for code, pattern in patterns.items()
                  if len(matches := re.findall(pattern, page, re.MULTILINE)) == 1}
        # Older profiles print program counts and percentages on a different
        # page. The teacher table also has a Special Education row.
        program_rows = []
        campus_number = re.compile(rf"^\s*Campus Number:[ \t]*{re.escape(campus)}(?=[ \t]|$)", re.MULTILINE)
        for program_page in report.split("\f"):
            if f"{period} Campus" not in program_page or not campus_number.search(program_page):
                continue
            _, heading, grid = program_page.partition("Student Enrollment by Program:")
            if heading:
                student_rows, boundary, _ = grid.partition("Teachers by Program")
                _require(bool(boundary), "Archived TAPR report lacks the end of the student program table")
                program_rows.extend(re.findall(
                    r"^\s*Special Education[ \t]+([0-9,]+)[ \t]+([0-9.]+)%", student_rows, re.MULTILINE,
                ))
        _require(len(program_rows) <= 1, "Archived TAPR report has multiple Special Education program rows")
        if program_rows:
            raw_count, rate = program_rows[0]
            count = raw_count.replace(",", "")
            _require(result.get("CPETSPEC", count) == count,
                     "Archived TAPR student and program sections disagree on special education membership")
            result.update(CPETSPEC=count, CPETSPEP=rate)
        return result

    rows = _Rows(report).rows
    grid = (["", "Membership", "Enrollment"] if year >= 2020
            else ["Student Information", "Count", "Percent", "District", "State"])
    _require(rows[1:2] == [[f"{period} Student Information"]] and len(rows) > 2
             and any(f"({campus})" in cell for cell in rows[2]) and grid in rows[:8],
             "Named TAPR report does not identify the campus, measurement year and membership grid")
    result = {}
    for label, count, rate in (
        ("Total Students", "CPETALLC", None),
        ("Economically Disadvantaged", "CPETECOC", "CPETECOP"),
        ("Special Education", "CPETSPEC", "CPETSPEP") if year >= 2020
        else ("Total Students with Disabilities", "CPETSPEC", None),
    ):
        matches = [row for row in rows if len(row) >= 3 and row[0] == label]
        if len(matches) == 1:
            row, = matches
            result[count] = row[1].replace(",", "")
            if rate:
                result[rate] = row[2].removesuffix("%")
    return result


def _verify_historical_campus_witness(store: ProvenanceStore, source: _CampusSource, table: pa.Table) -> None:
    import pyarrow.compute as pc

    report_id = source.selection.witness["report"]
    receipt = store.read_record(report_id)
    _require(receipt["kind"] == "acquisition" and receipt["method"] == "download"
             and receipt["requested_url"] == receipt["resolved_url"] == source.report_url
             and receipt["artifact"]["sha256"] == source.report_sha256,
             "Campus membership control does not match the reviewed named report")
    report = store.verify_artifact(source.report_sha256)
    extraction_id = source.selection.witness.get("extraction")
    if extraction_id:
        extraction = store.read_record(extraction_id)
        _require(extraction["kind"] == "processing" and extraction["inputs"] == [report_id]
                 and extraction["processor"] == "pdftotext" and extraction["parameters"]["mode"] == "layout",
                 "Archived TAPR text extraction does not bind its original named PDF")
        report = store.verify_artifact(extraction["outputs"]["text"]["sha256"])
    controls = _historical_campus_report_cells(
        report.read_text(encoding="utf-8" if extraction_id else "cp1252"),
        source, pdf_extraction=bool(extraction_id),
    )
    matches = table.filter(pc.call_function("equal", [table[_CAMPUS], source.control_campus])).to_pylist()
    values = source.control_values
    _require(values is not None and len(matches) == 1
             and all(code in controls and controls[code] == values[code]
                     and Decimal(matches[0][field]) == Decimal(controls[code])
                     for field, (code, _, _) in source.fields.items()),
             "Campus membership values disagree with the reviewed cells in the named report")


def _qualify_campus_edition(release: DataRelease, store: ProvenanceStore, source: _CampusSource) -> int:
    selection = source.selection
    edition = _campus_edition(source)
    labels, expected = _campus_rows(store, source)
    if source is _CAMPUS_LATEST:
        _verify_campus_2025_witness(store, expected)
    else:
        _verify_historical_campus_witness(store, source, expected)
    view = release.series(selection.target_dataset, *source.fields, scope="campus", years=(selection.year,))
    [binding] = view.provenance()["sources"]
    provenance = binding["provenance"]
    [acquisition] = release.catalog.acquisitions(edition.dataset, edition=edition)
    period = selection.period.to_dict()
    selected = {field["field"]: (field["code"], field["label"], field["unit"], field["period"])
                for header in provenance["columns"] for field in header["fields"] if field["selected"]}
    _require(_campus_source_matches(acquisition, source)
             and selected == {field: (code, labels[position - 1], unit, period)
                              for field, (code, position, unit) in source.fields.items()},
             "Campus membership acquisition, codes, units or measurement period differ")
    schema, = (item for item in provenance["source"]["references"] if item["reference_id"] == "membership_projection")
    schema_id, = schema["provenance_ids"]
    closure = store.verify_record_closure([provenance["artifact"]["processing_receipt"]])
    _require({acquisition["record_id"], schema_id, selection.acquisition, *selection.witness.values()} <= set(closure),
             "Campus membership source, schema or witness is outside the processing closure")
    _require(view.to_arrow().select(expected.column_names).sort_by(_RECORD).equals(expected.sort_by(_RECORD)),
             "Campus membership values, statuses or coordinates differ from the bulk CSV")
    output = io.BytesIO()
    release.table(edition).to_csv(output, restore_original_headers=True)
    reader = csv.DictReader(io.StringIO(output.getvalue().decode("utf-8"), newline=""))
    ordered_fields = sorted(source.fields.items(), key=lambda item: item[1][1])
    expected_columns = {_CAMPUS: "CAMPUS", **{field: info[0] for field, info in ordered_fields}}
    exported = list(reader)
    lookup = {row["CAMPUS"]: row for row in exported}
    _require(reader.fieldnames == list(expected_columns.values()) and len(lookup) == len(exported) == expected.num_rows
             and all(lookup.get(row["tapr_raw_campus_number"])
                     == {code: row[f"tapr_raw_{field}"] for field, code in expected_columns.items()}
                     for row in expected.to_pylist()),
             "Campus membership CSV does not preserve the original publisher headers and tokens")
    return expected.num_rows


def _qualify_campus_membership(release: DataRelease, store: ProvenanceStore,
                              sources: Sequence[_CampusSource]) -> dict:
    _require(release.offline, "Campus TAPR membership qualification requires an offline child release")
    _require({item["edition_id"] for item in release.catalog.editions(include_metadata=False)}
             == {_campus_edition(source).identity for source in sources},
             "Campus membership child does not contain the exact reviewed editions")
    release.verify()
    return {
        "status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, "build_id": release.build_id,
        "edition_rows": {source.selection.year: _qualify_campus_edition(release, store, source) for source in sources},
        "original_header_csv": True, "independent_publisher_witnesses": len(sources),
    }


def qualify_campus_tapr_membership_2025(release: DataRelease, store: ProvenanceStore) -> dict:
    """Replay every selected field plus the independent named campus report."""
    result = _qualify_campus_membership(release, store, (_CAMPUS_LATEST,))
    rows = result.pop("edition_rows")[2025]
    return {**result, "rows": rows,
            "qualification_scope": "2024–25 campus TAPR total, economic disadvantage, and special education membership"}


def qualify_campus_tapr_membership_history(release: DataRelease, store: ProvenanceStore) -> dict:
    """Replay each registered campus edition and its independently checked fields."""
    return _qualify_campus_membership(
        release, store, _campus_history(original=release.manifest_sha256 == _CAMPUS_HISTORY_ORIGINAL),
    )


def _prepare_campus(stage: Path, store: ProvenanceStore, source: _CampusSource,
                    stores: Sequence[ProvenanceStore]) -> tuple[
    dict[str, Any], tuple[_Selection, pa.Table, dict, list[str], str]
]:
    selection = source.selection
    year = selection.year
    title = f"{year - 1}–{year % 100:02d} TAPR Campus Student Information"
    closure = [selection.acquisition, *selection.witness.values()]
    for receipt in closure:
        _retain(store, stores, receipt)
    labels, table = _campus_rows(store, source)
    period = selection.period.to_dict()
    dataset = selection.target_dataset
    fields: list[dict[str, Any]] = [
        {"code": "CAMPUS", "label": labels[0], "field": _CAMPUS, "disposition": "identity",
         "dictionary_status": "not_applicable", "publisher_type": None, "publisher_description": None},
    ]
    fields.extend({"code": code, "label": labels[position - 1], "field": field, "disposition": "fact",
                   "dictionary_status": "not_documented", "publisher_type": None, "publisher_description": None}
                  for field, (code, position, _) in sorted(source.fields.items(), key=lambda item: item[1][1]))
    for position, field in enumerate(fields, 1):
        field["position"] = position
    codes = [field["code"] for field in fields]
    mapping_name = "campus-membership-columns.json" if source is _CAMPUS_LATEST else f"campus-membership-columns-{year}.json"
    mapping = stage / mapping_name
    mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
        "dataset": dataset, "edition": str(year), "source_only": True, "tables": [{
            "table": _TABLE, "metric_period": period, "fields": fields, "input_sha256": source.raw_sha256,
            "source_schema_sha256": source_schema_fingerprint([field["label"] for field in fields], codes),
        }],
    }]}) + "\n", encoding="utf-8")
    mapping_id = store.record_acquisition(mapping, ResolvedDataset(
        f"reference:{dataset}:membership_projection", "reference", year, year, "",
        DatasetMetadata(title="Reviewed TAPR campus membership columns")))
    closure.append(mapping_id)
    raw = store.verify_artifact(source.raw_sha256)
    bound = store.record_acquisition(raw, ResolvedDataset(dataset, "data_sources", year, year, "",
        DatasetMetadata(title=title, version=str(year), period=selection.period)),
        parameters={"original_publisher_receipt": selection.acquisition})
    closure.append(bound)
    publisher = store.read_record(selection.acquisition)
    report = store.read_record(selection.witness["report"])
    config = {
        "path": f"provenance/objects/{source.raw_sha256}",
        "reader": {"encoding": "cp1252", "profiles": {"source": {"column_schema": mapping.name}}},
        "metadata": {"title": title, "publisher": "Texas Education Agency",
                     "source_url": f"https://rptsvr1.tea.texas.gov/perfreport/tapr/{year}/index.html",
                     "version": str(year), "period": period, "identifiers": [_CAMPUS], "provenance_ids": [bound],
                     "metrics": {field: {"field": field, "unit": unit, "period": period}
                                 for field, (_, _, unit) in source.fields.items()},
                     "references": [{"reference_id": "membership_projection", "role": "schema", "path": mapping.name,
                                     "reviewed_sha256": file_identity(mapping)["sha256"], "provenance_ids": [mapping_id]},
                                    {"reference_id": "publisher_download", "role": "source_notes",
                                     "title": "Original statewide campus data download", "url": publisher["source_metadata"]["source_url"],
                                     "reviewed_sha256": source.raw_sha256, "provenance_ids": [selection.acquisition]},
                                    {"reference_id": "publisher_witness", "role": "source_notes",
                                     "title": "Highland Park Elementary TAPR Student Information",
                                     "url": report["requested_url"], "reviewed_sha256": report["artifact"]["sha256"],
                                     "provenance_ids": [selection.witness["report"]]}]},
    }
    recipe = {"operation": "typed_tapr_campus_membership", "publisher_csv_header_row": selection.header_record,
              "publisher_csv_columns": {_CAMPUS: 1, **{field: info[1] for field, info in source.fields.items()}}}
    return config, (selection, table, recipe, closure, source.raw_sha256)



def _materialize_campus_membership(*, sources: Sequence[ProvenanceStore], output: Path,
                                   reviewed: Sequence[_CampusSource]) -> Path:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".tapr-campus-membership-", dir=output.parent) as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        configurations, prepared = {}, []
        for source in reviewed:
            config, edition = _prepare_campus(stage, store, source, sources)
            configurations[source.selection.year] = config
            prepared.append(edition)
        manifest = _publish_student_tables(stage, store, {
            "data_sources": {_CAMPUS_2025.target_dataset: configurations},
        }, prepared)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        _qualify_campus_membership(release, store, reviewed)
        _install_candidate(stage, output)
    return output / "release.json"


def materialize_campus_tapr_membership_2025(*, sources: Sequence[ProvenanceStore], output: Path) -> Path:
    """Build a private one-edition campus membership child from reviewed publisher evidence."""
    return _materialize_campus_membership(sources=sources, output=output, reviewed=(_CAMPUS_LATEST,))


def materialize_campus_tapr_membership_history(*, sources: Sequence[ProvenanceStore], output: Path) -> Path:
    """Build the reviewed 2014–15 through 2023–24 campus TAPR membership editions."""
    return _materialize_campus_membership(sources=sources, output=output, reviewed=_campus_history())


def qualify_tapr_membership_history(release: DataRelease, store: ProvenanceStore, *,
                                    require_registered: bool = True, candidate_special: bool = False) -> dict[str, Any]:
    """Replay both publisher series and the qualified query and export columns."""
    _, selections, registered, economic_pin, special_pin = _review()
    pin = release.manifest_sha256
    _require(release.offline and (not require_registered or pin in (registered, economic_pin, special_pin)),
             "Select the registered offline historical TAPR membership manifest")
    release.verify()
    editions = release.catalog.editions(include_metadata=False)
    _require({(row["dataset"], row["edition"], row["scope"], row["table"]) for row in editions} ==
             {(selection.target_dataset, str(selection.year), selection.scope, _TABLE) for selection in selections},
             "TAPR historical membership child differs from the reviewed district and state editions")
    special = pin == special_pin or (not require_registered and candidate_special)
    economic = pin in {economic_pin, special_pin} or (not require_registered and pin != registered)
    fields = (_FIELD, *_ECONOMIC_FIELDS, *_SPECIAL_FIELDS) if special else (
        (_FIELD, *_ECONOMIC_FIELDS) if economic else (_FIELD,)
    )
    counts = {"district": 0, "state": 0}
    special_counts: dict[tuple[str, int], int] = {}
    for selection in selections:
        dataset = selection.target_dataset
        series = release.series(dataset, *fields, scope=selection.scope, years=(selection.year,))
        [source] = series.provenance()["sources"]
        provenance = source["provenance"]
        [acquisition] = provenance["edition_acquisitions"]
        columns = {item["field"]: (item["code"], item["unit"], item["period"])
                   for header in provenance["columns"] for item in header["fields"] if item["selected"]}
        codes = (selection.code, *selection.economic_codes) if economic else (selection.code,)
        if special:
            codes = (*codes, *selection.special_education_codes)
        units = tuple("percent" if field.endswith("_percent") else "count" for field in fields)
        _require(acquisition["record_id"] == selection.acquisition and
                 columns == {field: (code, unit, selection.period.to_dict())
                             for field, code, unit in zip(fields, codes, units, strict=True)},
                 "Historical TAPR membership code, acquisition, unit, or measurement period differs")
        processing = store.verify_record_closure([provenance["artifact"]["processing_receipt"]])
        _require(set(selection.witness.values()) <= set(processing), "Membership leaf does not retain the independent publisher evidence")
        raw = _input(store, selection.acquisition, selection.year)
        header, facts, subgroup = _publisher_rows(raw, selection, economic=economic, special=special)
        _require({key: fact.literal for key, fact in facts.items()} == _witness(store, selection, subgroup, special=special),
                 f"TAPR and independent TEA membership observations differ for {selection.scope} {selection.year}")
        if special:
            special_counts[selection.scope, selection.year] = sum(int(values[2]) for values in subgroup.values())
            source_receipt = processing[provenance["artifact"]["processing_receipt"]]
            recipe = source_receipt["parameters"]["recipe"]
            coordinates = {field: header.index(code) + 1 for field, code in zip(fields, codes, strict=True)}
            if selection.key_columns:
                coordinates[_DISTRICT] = header.index("DISTRICT") + 1
            upstream = processing.get(recipe["input_processing_receipt"], {})
            _require(recipe["operation"] == _SPECIAL_OPERATION and recipe["source_manifest"] == economic_pin
                     and recipe["publisher_csv_header_row"] == selection.header_record
                     and recipe["publisher_csv_columns"] == coordinates
                     and selection.acquisition in source_receipt["inputs"]
                     and recipe["input_processing_receipt"] in source_receipt["inputs"]
                     and upstream.get("kind") == "processing"
                     and upstream["dataset"] == dataset
                     and selection.acquisition in upstream["inputs"]
                     and any(output["sha256"] == recipe["input_leaf"] for output in upstream["outputs"].values()),
                     "The historical special education leaf differs from its retained source coordinates or parent input")
            dictionary, documented = _special_crosswalk(selection, raw.name, header)
            if dictionary:
                references = provenance["source"]["references"]
                evidence = next((entry for entry in references if entry["reference_id"] == "membership_dictionary"), None)
                _require(evidence is not None and evidence["reviewed_sha256"] == sha256(dictionary).hexdigest()
                         and set(evidence["provenance_ids"]) <= processing.keys(),
                         "The historical special education leaf must retain its reviewed TEA dictionary crosswalk")
                key = EditionKey.from_dict(provenance["edition"])
                projected_headers = {code: _code_mapping(release, key, code) for code in documented}
                attributes = ("label", "publisher_description", "publisher_type", "dictionary_status")
                _require(all(all(projected_headers[code][key] == entry[key] for key in attributes)
                             for code, entry in documented.items()),
                         "The historical special education leaf differs from the reviewed TEA dictionary")
        expected = _arrow(facts, bool(selection.key_columns), subgroup, special=special)
        actual = series.to_arrow()
        _require(actual.select(expected.column_names).sort_by(_RECORD).equals(expected.sort_by(_RECORD)),
                 "Historical TAPR query differs from its literal count, source row, or observed status")
        output = io.BytesIO()
        release.observations(dataset, *fields, school_year=selection.year, scope=selection.scope).to_csv(output, restore_original_headers=True)
        reader = csv.DictReader(io.StringIO(output.getvalue().decode("utf-8"), newline=""))
        exported = list(reader)
        _require(reader.fieldnames is not None and set(codes) <= set(reader.fieldnames) and len(exported) == len(facts)
                 and {row.get("DISTRICT"): tuple(row[code] for code in codes) for row in exported}
                 == {fact.district_literal: (fact.literal, *subgroup.get(key, ())) for key, fact in facts.items()},
                 "Historical TAPR original-header CSV did not preserve the reviewed values and source coordinates")
        counts[selection.scope] += len(facts)
    if special:
        _require({year: count for (scope, year), count in special_counts.items() if scope == "district"}
                 == {year: count for (scope, year), count in special_counts.items() if scope == "state"},
                 "The archived district special education counts differ from direct Texas membership counts")
    if economic:
        for scope in counts:
            years = tuple(sorted(selection.year for selection in selections if selection.scope == scope))
            series = release.series(f"{scope}_tapr_student_membership", *fields, scope=scope, years=years)
            _require(sum(batch.num_rows for batch in series.iter_batches()) == counts[scope],
                     "Historical TAPR multi-year membership does not preserve each original publisher row")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, "build_id": release.build_id,
            "qualification_scope": (
                "Historical district and Texas TAPR membership, economic disadvantage and special education"
                if special else "Historical district and Texas TAPR membership counts and economic disadvantage percentages"
                if economic else "Historical district and Texas TAPR all-student membership counts"
            ),
            "editions": len(selections), "observations": counts, "independent_publisher_witnesses": len(selections),
            "original_header_csv": True}
