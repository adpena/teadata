"""Prepare the exact 2026 DDES campus attendance edition for 2024–25."""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pyarrow as pa

from .analytical import write_leaf_artifact
from .column_schema import _unique_object, source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DataPeriod, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import BuildRecorder, ContractError, canonical_json
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes

if TYPE_CHECKING:
    from collections.abc import Mapping

DATASET = "campus_distinction_designations_attendance"
TABLE = "campus_attendance"
EDITION = 2026
PERIOD = DataPeriod("school_year", 2024, 2025)
SOURCE_SHA256 = "51f424fc8b0fceda0f988caaece8760a30e99aacaac73bdbdcf53f7b71222f87"
DICTIONARY_SHA256 = "95ae29f664788eb44f25f9bb3919ac785f3bd043677fa39363c416f7fff94799"
MANUAL_SHA256 = "563e4ef39c8b2c1a56f86a9c804412def527038947751b56fa2381d0a6d613fe"
SOURCE_PAGE = "https://rptsvr1.tea.texas.gov/perfreport/account/acct_download.html?year=2026"
DICTIONARY_URL = ("https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas"
                  "&_debug=0&ccyy=2026&sumlev=C&dsname=DDES&prgopt=reports/acct/dd/dd_reference.sas")
MANUAL = ("https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/"
          "performance-reporting/chapter-6-2026-distinction-designations-1.pdf")
_METRICS = (
    ("CA0AT25N", "Days Present", "attendance_all_students_days_present", "student_days"),
    ("CA0AT25D", "Days Membership", "attendance_all_students_days_membership", "student_days"),
    ("CA0AT25R", "Rate", "attendance_all_students_percent", "percent"),
)
_NOTES = (
    "Attendance values published for campus distinction designations, covering grades 1–12. "
    "At least 1,800 days in membership are required to use the rate as a distinction indicator. "
    "Blank source cells identify no reason. "
    "This edition has its own reporting roster and does not replace general TAPR or TPRS attendance."
)


def _read_projection(raw: bytes, dictionary: bytes) -> tuple[pa.Table, list[dict], dict, int]:
    reader = csv.reader(io.StringIO(raw.decode("latin-1"), newline=""), strict=True)
    labels, codes = next(reader), next(reader)
    positions = [codes.index(code) for code, _, _, _ in _METRICS]
    if (len(labels) != len(codes) or len(set(codes)) != len(codes) or codes[0] != "CAMPUS"
            or tuple(positions) != (102, 103, 104)
            or any(labels[i] != "Campus 2025 Attendance: All Students " + label
                   for i, (_, label, _, _) in zip(positions, _METRICS, strict=True))):
        raise ContractError("The DDES attendance header differs from the retained dictionary.")
    campus_ids = set()
    rows = []
    observed = 0
    for source_row, row in enumerate(reader, 3):
        if len(row) != len(codes):
            raise ContractError(f"Malformed DDES row {source_row}.")
        campus = row[0].removeprefix("'")
        if re.fullmatch(r"[0-9]{9}", campus) is None or campus in campus_ids:
            raise ContractError(f"Invalid or repeated DDES campus at row {source_row}.")
        campus_ids.add(campus)
        tokens = tuple(row[index] for index in positions)
        if tokens == ("", "", ""):
            values, status = (None, None, None), "missing"
        else:
            if any(re.fullmatch(r"[0-9]+(?:\.[0-9])?", token) is None for token in tokens):
                raise ContractError(f"Unexpected DDES attendance token at row {source_row}.")
            values = tuple(Decimal(token) for token in tokens)
            present, membership, rate = values
            if not (0 <= present <= membership and membership >= 1800
                    and (100 * present / membership).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == rate):
                raise ContractError(f"DDES attendance controls disagree at row {source_row}.")
            observed += 1
            status = "observed"
        result = {"campus_number": campus, "source_row": source_row}
        for (_, _, name, _), token, value, index in zip(_METRICS, tokens, values, positions, strict=True):
            result.update({name: value, name + "_raw": token, name + "_status": status,
                           name + "_source_column": index + 1})
        rows.append(result)
    schema = {"campus_number": pa.string(), "source_row": pa.int32()}
    fields = [{"position": 1, "code": codes[0], "label": labels[0], "field": "campus_number",
               "disposition": "identity", "dictionary_status": "not_applicable",
               "publisher_type": None, "publisher_description": None}]
    support = {}
    published_definitions = {
        row[0]: (row[1], row[3]) for row in _Rows(dictionary.decode("latin-1")).rows if len(row) == 4
    }
    for position, (source_column, (code, _, field, unit)) in enumerate(zip(positions, _METRICS, strict=True), 2):
        label = labels[source_column]
        if published_definitions.get(code) != ("Number", label):
            raise ContractError(f"The DDES dictionary differs for {code}.")
        schema.update({field: pa.decimal128(14 if unit == "student_days" else 4, 1),
                       field + "_raw": pa.string(), field + "_status": pa.string(),
                       field + "_source_column": pa.int16()})
        support[field] = {"raw": field + "_raw", "status": field + "_status",
                          "auxiliary": [field + "_source_column"]}
        fields.append({"position": position, "code": code, "label": label, "field": field, "disposition": "fact",
                       "dictionary_status": "documented", "publisher_type": "Number",
                       "publisher_description": label})
    return (pa.Table.from_pylist(rows, schema=pa.schema(schema)), fields,
            {"fields": support, "context": ["source_row"]}, observed)


def prepare_distinction_attendance(store: ProvenanceStore, *, intake: Path, intake_sha256: str,
                                   output: Path) -> dict:
    """Seal a separate source candidate. Normal release qualification is independent."""
    document = intake.read_bytes()
    if sha256(document).hexdigest() != intake_sha256:
        raise ContractError("The DDES intake differs from its trusted digest.")
    receipts: Mapping[str, str] = json.loads(document, object_pairs_hook=_unique_object)
    if not isinstance(receipts, dict) or receipts.keys() != {"csv", "dictionary", "methodology"}:
        raise ContractError("Supply the retained DDES CSV, dictionary and methodology acquisition receipts.")
    originals = (receipts["csv"], receipts["dictionary"], receipts["methodology"])
    digests = (SOURCE_SHA256, DICTIONARY_SHA256, MANUAL_SHA256)
    sources = tuple(store.read_record(receipt) for receipt in originals)
    for record, digest in zip(sources, digests, strict=True):
        if record["kind"] != "acquisition" or record["artifact"]["sha256"] != digest:
            raise ContractError("DDES acquisition mapping differs from the exact source bytes.")
    raw, dictionary, methodology = (store.verify_artifact(digest).read_bytes() for digest in digests)
    if tuple(sha256(payload).hexdigest() for payload in (raw, dictionary, methodology)) != digests:
        raise ContractError("DDES source bytes changed while reading the retained inputs.")
    table, fields, support, observed = _read_projection(raw, dictionary)
    if (table.num_rows, observed) != (9105, 7828):
        raise ContractError("DDES campus coverage differs from the reviewed source inventory.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".ddes-attendance-", dir=output.parent) as scratch:
        stage = Path(scratch)
        target = ProvenanceStore(stage / "provenance")
        for receipt in originals:
            target.copy_record_from(store, receipt)
        crosswalk = {"schema_version": 2, "mapping_version": 1, "datasets": [{
            "dataset": DATASET, "edition": str(EDITION), "source_only": True, "tables": [{
                "table": TABLE, "metric_period": PERIOD.to_dict(), "input_sha256s": list(digests),
                "source_schema_sha256": source_schema_fingerprint(
                    [field["label"] for field in fields], [field["code"] for field in fields]),
                "fields": fields,
            }],
        }]}
        schema = stage / "campus-distinction-attendance-columns.json"
        schema_bytes = canonical_json(crosswalk).encode()
        schema.write_bytes(schema_bytes)
        schema_receipt = target.record_acquisition(schema, ResolvedDataset(
            "reference:campus-distinction-attendance-crosswalk", "reference", EDITION, EDITION, "",
            DatasetMetadata(title="Campus Distinction Designations attendance field crosswalk")))
        metadata = {"title": "2026 Campus Distinction Designations attendance for 2024–25",
                    "publisher": "Texas Education Agency", "version": str(EDITION), "period": PERIOD.to_dict(),
                    "source_url": SOURCE_PAGE, "notes": _NOTES,
                    "identifiers": ["campus_number"],
                    "metrics": {name: {"field": name, "unit": unit} for _, _, name, unit in _METRICS},
                    "references": [
                        {"reference_id": "source_dictionary", "role": "data_dictionary", "url": DICTIONARY_URL,
                         "reviewed_sha256": DICTIONARY_SHA256, "provenance_ids": [receipts["dictionary"]]},
                        {"reference_id": "designation_rules", "role": "methodology", "url": MANUAL,
                         "reviewed_sha256": MANUAL_SHA256, "provenance_ids": [receipts["methodology"]]},
                        {"reference_id": "field_crosswalk", "role": "schema", "path": schema.name,
                         "reviewed_sha256": sha256(schema_bytes).hexdigest(), "provenance_ids": [schema_receipt]},
                    ]}
        config = load_config_bytes(canonical_json({"data_sources": {DATASET: {EDITION: {
            "path": f"provenance/objects/{SOURCE_SHA256}", "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": schema.name}}},
        }}}}).encode(), path=stage / "source-config.json")
        source = config.resolve_dataset(DATASET, EDITION, exact=True, reader_profile="source")
        recorder = BuildRecorder(config, target)
        key = EditionKey(DATASET, str(EDITION), EditionKey.source_revision(digests), "campus", TABLE,
                         "one row per campus_number")
        recipe = {"operation": "campus_distinction_attendance", "measurement_period": PERIOD.to_dict()}
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
            columns=table.column_names, key_columns=["campus_number"], rows=table.num_rows, inputs=digests,
            recipe=recipe, toolchain=toolchain, column_support=support)
        serialized = canonical_json(contract)
        leaf = stage / (sha256(serialized.encode()).hexdigest() + ".parquet")
        physical = write_leaf_artifact(leaf, table.to_batches(max_chunksize=1024), contract=contract, batch_bytes=2**20)
        processing = target.record_processing(dataset=DATASET, inputs=(*originals, schema_receipt), outputs={"leaf": leaf},
            processor=__name__, code_version=recorder.processor_sha256,
            parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
            validation={"candidate": True, "raw_tokens_replayed": True})
        ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, serialized, processing, "leaf")
        recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=originals)
        release = DataRelease(publish_release(stage, recorder.catalog(schema_version=4), schema_version=4), offline=True)
        release.verify()
        if not release.table(key).to_arrow().replace_schema_metadata(None).equals(table):
            raise ContractError("The DDES candidate did not round trip exact tokens and values.")
        _install_candidate(stage, output)
    return {"status": "PREPARED_DDES_ATTENDANCE", "manifest_sha256": release.manifest_sha256,
            "edition": key.to_dict(), "observations": 7828, "blank_rows": 1277}
