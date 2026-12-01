"""Seal the selected historical TAPR attendance leaves for later composition."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
import platform
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import BuildRecorder, ContractError, canonical_json
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .tapr_attendance import MEASUREMENT_YEAR, _attendance_fields, _reviewed_request, attendance_batches
from .teadata_config import load_config, load_config_bytes

if TYPE_CHECKING:
    import pyarrow as pa


_EDITION = "2025"
_TABLE = "historical_attendance_rate"
_POLICY = "tapr_attendance_2025"
_MASKING = "d6e0ebd212d2ff9059be932b3d8e56d575b18608029affb2f12f24269cf6089d"
_WITNESSES = {
    "district": ("227901", "Austin Isd", "District", "f54fd6cc11aed8cb4680fbb5c4591d2caa7fd26ea196c8ad324ca14bada6a61d"),
    "campus": ("227901002", "Austin H S", "Campus", "430eeb7690c90130c73eea9c49f296a578abad5ac0be0ebdd7ac665efe8bfd17"),
}


def _named_match(store: ProvenanceStore, scope: str, table: pa.Table) -> tuple[str, str, str, int]:
    import pyarrow.compute as pc

    identifier, name, column, receipt = _WITNESSES[scope]
    record = store.read_record(receipt)
    url = urlsplit(record["requested_url"])
    query = parse_qs(url.query)
    expected = {"ccyy": [_EDITION], "id": [identifier], "lev": [scope[0].upper()],
                "prgopt": ["reports/tapr/attendgrad.sas"]}
    if (record["method"] != "download" or record["downloaded_at"] is None
            or url._replace(query="").geturl() != "https://rptsvr1.tea.texas.gov/cgi/sas/broker"
            or any(query.get(key) != value for key, value in expected.items())):
        raise ContractError(f"Unexpected TAPR named attendance witness for {scope}")
    raw = store.verify_artifact(record["artifact"]["sha256"]).read_text(encoding="latin-1")
    rows = [row for row in _Rows(raw).rows if row]
    if (["2024-25 Attendance, Graduation, and Dropout Rates"] not in rows
            or not any(len(row) == 1 and row[0].casefold().startswith(name.casefold()) for row in rows)):
        raise ContractError(f"TAPR named report heading or geography differs for {scope}")
    headings = {
        "AfricanAmerican": "african_american", "Hispanic": "hispanic", "White": "white",
        "AmericanIndian": "american_indian", "Asian": "asian", "PacificIslander": "pacific_islander",
        "TwoorMoreRaces": "two_or_more_races", "SpecialEd": "special_education",
        "EconDisadv": "economically_disadvantaged", "EB/EL": "eb_el",
    }
    section = rows.index(["Attendance Rate"])
    heading = rows[section - 1]
    offset = heading.index(column)
    if "State" not in heading[:offset] or tuple(value.replace(" ", "") for value in heading[offset + 1:]) != tuple(headings):
        raise ContractError(f"TAPR named report subgroup grid differs for {scope}")
    rate_row, = [row for row in rows[section + 1:section + 3] if row[0] == "2023-24"]
    selected = table.filter(pc.call_function("equal", [table[f"{scope}_number"], identifier]))
    if selected.num_rows != 1 or len(rate_row) != len(heading):
        raise ContractError(f"TAPR named report rate row differs for {scope} {identifier}")
    for population, display in zip(("all_students", *headings.values()), rate_row[offset:], strict=True):
        status = selected[f"attendance_status_attendance_{population}_percent"][0].as_py()
        if status == "observed":
            expected_rate = f"{selected[f'attendance_{population}_percent'][0].as_py():.1f}%"
        else:
            expected_rate = {"suppressed": "*", "missing": "-"}[status]
        if display != expected_rate:
            raise ContractError(f"Published attendance rate differs for {scope} {identifier} {population}")
    return receipt, identifier, rate_row[offset], 1 + len(headings)


def _scope_config(stage, target, store, witness_store, configured, request, scope, fields):
    acquisition, = configured.metadata.provenance_ids
    original = store.read_record(acquisition)
    raw_sha = original["artifact"]["sha256"]
    if original["method"] != "download" or raw_sha != request.mapping["input_sha256"]:
        raise ContractError("TAPR attendance input differs from the reviewed acquisition")
    receipt = _WITNESSES[scope][3]
    named = witness_store.read_record(receipt)
    references = []
    for item in configured.metadata.references:
        reference = item.to_dict()
        if item.path:
            raw = files("teadata").joinpath(item.path).read_bytes()
            if sha256(raw).hexdigest() != item.reviewed_sha256:
                raise ContractError("The original TAPR source reference differs from its reviewed hash")
            path = stage / f"{scope}-{item.reference_id}-{Path(item.path).name}"
            path.write_bytes(raw)
            reference["path"] = path.name
        if reference["role"] == "schema":
            reference["role"] = "source_notes"
        references.append(reference)
    references.append({"reference_id": "attendance_witness", "role": "source_notes", "status": "available",
                       "title": "Independent TEA named attendance report", "url": named["requested_url"],
                       "reviewed_sha256": named["artifact"]["sha256"], "provenance_ids": [receipt]})
    roots = {acquisition, *(r for item in references[:-1] for r in item["provenance_ids"])}
    for record in roots:
        target.copy_record_from(store, record)
    target.copy_record_from(witness_store, receipt)
    roots.add(receipt)
    masking = witness_store.read_record(_MASKING)
    target.copy_record_from(witness_store, _MASKING)
    roots.add(_MASKING)
    references.append({"reference_id": "attendance_masking", "role": "masking_methodology", "status": "available",
                       "title": "2024–25 TAPR masking rules",
                       "url": masking["requested_url"], "reviewed_sha256": masking["artifact"]["sha256"],
                       "provenance_ids": [_MASKING]})

    identity, = [field for field in request.mapping["fields"] if field["field"] == request.key_field]
    projected: list[dict[str, Any]] = [{k: v for k, v in field.items() if k not in ("population", "measure", "publisher_field")}
                 | {"position": i} for i, field in enumerate((identity, *fields), 1)]
    source_columns = [field["code"] for field in projected]
    labels = [field["label"] for field in projected]
    period = {"kind": "school_year", "start_year": MEASUREMENT_YEAR - 1, "end_year": MEASUREMENT_YEAR}
    crosswalk = {"schema_version": 2, "mapping_version": 1, "datasets": [
        {"dataset": configured.dataset, "edition": _EDITION, "source_only": True,
         "tables": [{"table": _TABLE, "metric_period": period, "fields": projected, "input_sha256": raw_sha,
                     "source_schema_sha256": source_schema_fingerprint(labels, source_columns)}]}]}
    path = stage / f"{scope}-attendance-crosswalk.json"
    path.write_text(canonical_json(crosswalk) + "\n", encoding="utf-8")
    schema_ref = target.record_acquisition(path, ResolvedDataset(
        f"reference:{configured.dataset}:attendance_projection", "reference", 2025, 2025, "",
        DatasetMetadata(title="Exact historical TAPR attendance field projection"),
    ))
    references.append({"reference_id": "attendance_projection", "role": "schema", "status": "available",
                       "path": path.name, "reviewed_sha256": sha256(path.read_bytes()).hexdigest(),
                       "provenance_ids": [schema_ref]})
    roots.add(schema_ref)
    metadata = configured.metadata.to_dict()
    metadata.update(period=period, title=f"2025 TAPR published 2023–24 attendance by {scope}",
                    notes="Grades 1–12. Original published rates and day operands. Uniform -1 triples are "
                          "suppressed and blank triples are missing. Each denominator retains its literal "
                          "Days Membership heading, including fields omitted from the publisher dictionary.",
                    identifiers=[identity["field"]], references=references, value_policy=_POLICY,
                    metrics={field["field"]: {"field": field["field"],
                             "unit": "percent" if field["measure"] == "percent" else "student_days"} for field in fields})
    body = {"path": str(request.path), "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": path.name}}}}
    return body, roots, acquisition



def _support(fields: tuple[dict, ...], key_field: str) -> dict:
    return {"fields": {
        field["field"]: {"raw": "attendance_raw_" + field["field"],
                         "status": "attendance_status_" + field["field"]} for field in fields},
        "context": ["attendance_source_record", "attendance_raw_" + key_field]}


def materialize_tapr_attendance(store: ProvenanceStore, *, witness_store: ProvenanceStore, output: Path) -> dict:
    """Publish a local immutable native candidate using the canonical source reader."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .analytical import write_leaf_artifact

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tapr-attendance-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        stage = scratch / "bundle"
        stage.mkdir()
        target = ProvenanceStore(stage / "provenance")
        stages = {}
        authority = load_config()
        for scope in _WITNESSES:
            request = _reviewed_request(scratch, scope)
            fields = _attendance_fields(request, scope=scope)
            configured = authority.resolve_dataset(request.dataset, int(_EDITION), reader_profile="source")
            body, roots, acquisition = _scope_config(stage, target, store, witness_store, configured, request, scope, fields)
            raw_sha = store.read_record(acquisition)["artifact"]["sha256"]
            copyfile(store.verify_artifact(raw_sha), request.path)
            stages[scope] = request, fields, body, roots, acquisition

        configuration = {
            "data_sources": {request.dataset: {_EDITION: body} for request, _, body, _, _ in stages.values()},
            "value_policies": {_POLICY: {
                "reference_id": "attendance_masking",
                "tokens": {
                    "-1": {"status": "suppressed", "reason": "publisher_small_membership_days"},
                    "": {"status": "missing", "reason": "publisher_blank"},
                },
            }},
        }
        config_bytes = (canonical_json(configuration) + "\n").encode()
        config = load_config_bytes(config_bytes, path=stage / "source-config.input")
        recorder = BuildRecorder(config, target)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow"),
                     "platform": platform.platform(), "architecture": platform.machine()}
        coverage = {}
        for scope, (request, fields, _, roots, acquisition) in stages.items():
            source = config.resolve_dataset(request.dataset, int(_EDITION), reader_profile="source")
            table = pa.Table.from_batches(attendance_batches(scratch, scope=scope))
            witness, identifier, rate, compared = _named_match(witness_store, scope, table)
            raw_sha = target.read_record(acquisition)["artifact"]["sha256"]
            key = EditionKey(request.dataset, _EDITION, EditionKey.source_revision((raw_sha,)),
                             scope, _TABLE, f"one original publisher row per {request.key_field}")
            assert request.key_field is not None
            recipe = {"operation": "tapr_original_attendance_projection", "measurement_school_year": MEASUREMENT_YEAR,
                      "source_columns": {field["field"]: field["position"] for field in fields}}
            contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=[request.key_field], rows=table.num_rows,
                inputs=[raw_sha], recipe=recipe, toolchain=toolchain, column_support=_support(fields, request.key_field))
            encoded = canonical_json(contract)
            leaf = stage / (sha256(encoded.encode()).hexdigest() + ".parquet")
            physical = write_leaf_artifact(leaf, table.to_batches(), contract=contract, batch_bytes=8 * 1024**2)
            if not table.equals(pq.read_table(leaf).replace_schema_metadata(None)):
                raise ContractError("TAPR attendance leaf differs from the typed projection")
            statuses = Counter()
            for column in table.column_names:
                if column.startswith("attendance_status_") and column.endswith("_percent"):
                    statuses.update(table[column].to_pylist())
            coverage[scope] = {"rows": table.num_rows, "triples": dict(statuses), "named_witness": witness,
                               "named_identifier": identifier, "named_rate": rate, "named_compared": compared}
            processing = target.record_processing(dataset=request.dataset, inputs=sorted(roots), outputs={"leaf": leaf},
                processor="teadata.native_tapr_attendance", code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation=coverage[scope])
            ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, encoded, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=[acquisition])
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, offline=True)
        release.verify()
        result = {"status": "TYPED_TAPR_ATTENDANCE_CANDIDATE", "manifest_sha256": release.manifest_sha256,
                  "build_id": release.build_id, "measurement_school_year": MEASUREMENT_YEAR, "coverage": coverage}
        (stage / "MATERIALIZATION.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
        _install_candidate(stage, output)
        return result


def retained_tapr_attendance_evidence(release: DataRelease, store: ProvenanceStore) -> list[str]:
    """Return the verified original receipts and processing evidence."""
    return sorted(store.verify_record_closure([
        release.catalog.artifact_ref(identifier).processing_id for identifier in release.catalog.to_dict()["artifacts"]
    ]))


def qualify_tapr_attendance(release: DataRelease, store: ProvenanceStore) -> dict:
    """Replay the exact two publisher scopes and independent named reports."""
    import pyarrow as pa

    if not release.offline:
        raise ContractError("Historical TAPR qualification requires the selected offline release")
    refs = [release.catalog.artifact_ref(identifier) for identifier in release.catalog.to_dict()["artifacts"]]
    if len(refs) != 2 or {ref.edition.scope for ref in refs} != _WITNESSES.keys():
        raise ContractError("Historical TAPR attendance requires one district and one campus leaf")
    release.verify()
    coverage = {}
    with TemporaryDirectory(prefix="teadata-tapr-attendance-replay-") as directory:
        scratch = Path(directory)
        for ref in refs:
            key = ref.edition
            scope = key.scope
            source = _reviewed_request(scratch, scope)
            if ((key.dataset, key.edition, key.table) != (source.dataset, _EDITION, _TABLE)
                    or ref.contract["inputs"] != [source.mapping["input_sha256"]]):
                raise ContractError("Historical TAPR attendance leaf differs from its reviewed raw inputs")
            fields = _attendance_fields(source, scope=scope)
            names = tuple(field["field"] for field in fields)
            periods = release.catalog._field_periods(key, names)
            metadata = release.catalog.metadata(source.dataset, edition=key)
            records = store.verify_record_closure([ref.processing_id])
            processing = records[ref.processing_id]
            assert source.key_field is not None
            if (any(period.kind != "school_year" or period.end_year != MEASUREMENT_YEAR for period in periods.values())
                    or any(metadata.metrics[field["field"]].unit
                           != ("percent" if field["measure"] == "percent" else "student_days") for field in fields)
                    or ref.contract["column_support"] != _support(fields, source.key_field)
                    or processing["processor"] != "teadata.native_tapr_attendance"
                    or processing["code_version"] != ref.contract["producer"]["code_sha256"]):
                raise ContractError("Historical TAPR field periods, units, support or processing lineage differ")
            copyfile(store.verify_artifact(source.mapping["input_sha256"]), source.path)
            expected = pa.Table.from_batches(attendance_batches(scratch, scope=scope))
            actual = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
            public = release.table(key).to_arrow().select(expected.column_names).replace_schema_metadata(None)
            if not actual.equals(expected) or not public.equals(expected):
                raise ContractError(f"Historical TAPR physical or public values, raw tokens or identities differ for {scope}")
            witness, identifier, rate, compared = _named_match(store, scope, actual)
            coverage[scope] = {"rows": actual.num_rows, "literal_cells": actual.num_rows * len(fields),
                               "witness": witness, "identifier": identifier, "rate": rate, "named_compared": compared}
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "measurement_school_year": MEASUREMENT_YEAR, "coverage": coverage}
