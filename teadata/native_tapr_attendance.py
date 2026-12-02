"""Seal the selected historical TAPR attendance leaves for later composition."""

from __future__ import annotations

from collections import Counter
import csv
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
from .dataset_metadata import ArtifactRef, DatasetMetadata, EditionKey, ResolvedDataset, STATEWIDE_SINGLETON_GRAIN
from .manifest import BuildRecorder, ContractError, canonical_json
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .tapr import TAPR_SOURCE_KEYS
from .tapr_attendance import (ARCHIVE_EDITION_BY_YEAR, ARCHIVE_EDITIONS, _attendance_fields,
                              _measurement_year, _reviewed_request, attendance_batches,
                              attendance_table_name, is_archive_attendance)
from .teadata_config import load_config, load_config_bytes
from .values import ValuePolicy

if TYPE_CHECKING:
    import pyarrow as pa


_LEGACY_MASKING = "d6e0ebd212d2ff9059be932b3d8e56d575b18608029affb2f12f24269cf6089d"
_REMOTE_GUIDANCE = "0a48b8e0eca0e5146cae8e1178ae653ce327bb48387598b7dbfb060aebf442c6"
_GROUP_WITNESSES = {
    (2024, "state"): "a2f3017c282715239d79f70ae99b63730e5bab6b8f9ac245472b50717d8cdd15",
    (2024, "region"): "d52128f7e33ef6506e92fa0a7b7c5f096e04e88d4e429b8d0fa03992c8971d06",
    (2025, "state"): "eaf7bfbefd3a72591a25e749bac770df2dd67d2a48c1246dabf903b57d6abaaf",
    (2025, "region"): "df53fed1cc8d13c602d472f91df4b7c2f6ce35096ab69a22ac825ed8cf512d30",
}
_GEOGRAPHY = {
    "state": ("S", "State", ()),
    "region": ("13", "Region 13", ("Region 13",)),
    "district": ("227901", "Austin Isd", ("Region 13", "District")),
    "campus": ("227901002", "Austin H S", ("District", "Campus")),
}
_WITNESSES = {
    (2021, "state"): "7962e62ceae0dbb16c3a115aff7adf8ff4d7b220ad41072e070749b8b2e4ab30",
    (2021, "region"): "a8bf1714e530561decd86eb67633d29d0759122ce5d2e99f7eedf6f02319f6ac",
    (2021, "district"): "93f3909887653ea08fd425b3dbebf48a28609be75db5c24db3e5d220f1cee48e",
    (2021, "campus"): "a290d5f4d89783cdb59f033528abaa880541f550e9c6aeeabf4594aeec97653b",
    (2023, "state"): "aedc4aa2803eae46a3b166b31d36856217ae54ef1af42e79cc61df4b5a6555ea",
    (2023, "region"): "f27eb1cc13bf0416da7ff7d5c55df202033d66699e7a00916cd780f7e52ec932",
    (2023, "district"): "950276eacae3364c65d76ef74059adf373c3739ec9a0665ab30ec0569f6c691f",
    (2023, "campus"): "246e63a10765acfaf1d3ab026921ee1086dc50dbb6145aa535f528f5ce2e0670",
    (2024, "state"): "30ae14e8584dfc31b1cabaf6f96f6b9f074dc6c5f51da3b71f60b91f5d942b3f",
    (2024, "region"): "244b95dc860a4f0e1137270f5d06e5e145bd14fd3bad9ebfa6f59fdebc7b4d18",
    (2024, "district"): "5cff192a0cdf45f56673d620e8ee25d5942c671101bf1607163687d1971407d7",
    (2024, "campus"): "de8ed8ce27bc2c9dfadfcfaa0c3d49cfae859b88d91e1721d4355551bf53d718",
    (2025, "state"): "d84d8dc891072a2e4fe306ea6398db097a58aef4b323e4e65bb9744625959d91",
    (2025, "region"): "0a2802c1a39b3953a20553e1a2aac2fd3c7976ad2f6d8971155084b006ef7f4a",
    (2025, "district"): "f54fd6cc11aed8cb4680fbb5c4591d2caa7fd26ea196c8ad324ca14bada6a61d",
    (2025, "campus"): "430eeb7690c90130c73eea9c49f296a578abad5ac0be0ebdd7ac665efe8bfd17",
}
_LOCAL = ((2025, "district"), (2025, "campus"))
_EXPANSION = tuple(pair for pair in _WITNESSES if pair not in _LOCAL and pair[0] not in ARCHIVE_EDITIONS)


def _archive_cohort(edition: int) -> tuple[tuple[int, str], ...]:
    return tuple((edition, scope) for scope in TAPR_SOURCE_KEYS)


def _school_year_label(end: int) -> str:
    return f"{end - 1}-{end % 100:02d}"


def _archive_policy() -> dict[str, Any]:
    return {"reference_id": "masking", "tokens": {
        "-1": {"status": "suppressed", "reason": "publisher_small_membership_days"},
        "": {"status": "missing", "reason": "publisher_blank"},
        ".": {"status": "not_applicable", "reason": "publisher_no_membership_days"},
    }}


def _scope_notes(edition: int, year: int) -> str:
    notes = ("Grades 1–12. Original published rates and day operands. Uniform -1 triples are "
             "suppressed and blank triples are missing.")
    if edition not in ARCHIVE_EDITIONS:
        return notes + " Each denominator retains its literal Days Membership heading, including fields omitted from the publisher dictionary."
    notes += " Uniform dot triples mean no membership days. The original legacy export has a single code header."
    if year == 2021:
        return notes + " The 2020–21 reporting rules included remote synchronous and asynchronous attendance."
    if year == 2020:
        return notes + " TEA calculated 2019–20 attendance through the fourth six-week period due to COVID-19."
    if year == 2019:
        return notes + " The 2018–19 attendance measure covers the full school year."
    return notes


def _named_match(
    store: ProvenanceStore, scope: str, table: pa.Table, *, edition: int, measurement_year: int,
) -> tuple[str, str, str, int]:
    import pyarrow.compute as pc

    identifier, name, benchmarks = _GEOGRAPHY[scope]
    receipt = _WITNESSES[edition, scope]
    record = store.read_record(receipt)
    url = urlsplit(record["requested_url"])
    query = parse_qs(url.query)
    expected = {"ccyy": [str(edition)], "id": [identifier], "lev": [scope[0].upper()],
                "prgopt": ["reports/tapr/attendgrad.sas"]}
    if (record["method"] != "download" or record["downloaded_at"] is None
            or url._replace(query="").geturl() != "https://rptsvr1.tea.texas.gov/cgi/sas/broker"
            or any(query.get(key) != value for key, value in expected.items())):
        raise ContractError(f"Unexpected TAPR named attendance witness for {scope}")
    raw = store.verify_artifact(record["artifact"]["sha256"]).read_text(encoding="latin-1")
    rows = [row for row in _Rows(raw).rows if row]
    if ([f"{_school_year_label(edition)} Attendance, Graduation, and Dropout Rates"] not in rows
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
    expected_prefix = ["", "State", *benchmarks]
    offset = len(expected_prefix) - 1
    if (heading[:offset + 1] != expected_prefix
            or tuple(value.replace(" ", "") for value in heading[offset + 1:]) != tuple(headings)):
        raise ContractError(f"TAPR named report subgroup grid differs for {scope}")
    rate_row, = [row for row in rows[section + 1:section + 3] if row[0] == _school_year_label(measurement_year)]
    selected = table if scope == "state" else table.filter(pc.call_function("equal", [table[f"{scope}_number"], identifier]))
    if selected.num_rows != 1 or len(rate_row) != len(heading):
        raise ContractError(f"TAPR named report rate row differs for {scope} {identifier}")
    for population, display in zip(("all_students", *headings.values()), rate_row[offset:], strict=True):
        status = selected[f"attendance_status_attendance_{population}_percent"][0].as_py()
        if status == "observed":
            expected_rate = f"{selected[f'attendance_{population}_percent'][0].as_py():.1f}%"
        else:
            expected_rate = {"suppressed": "*", "missing": "-", "not_applicable": "-"}[status]
        if display != expected_rate:
            raise ContractError(f"Published attendance rate differs for {scope} {identifier} {population}")
    return receipt, identifier, rate_row[offset], 1 + len(headings)


def _group_match(store: ProvenanceStore, edition: int, scope: str, table: pa.Table,
                 fields: tuple[dict, ...]) -> int:
    receipt = _GROUP_WITNESSES.get((edition, scope))
    if receipt is None:
        return 0
    record = store.read_record(receipt)
    parameters = record["parameters"]
    controls = parameters["form_controls"]
    selection = dict(controls)
    expected = {"ccyy": str(edition), "sumlev": scope[0].upper(), "dsname": "DROP_ATT",
                "key": f"AT{(edition - 1) % 100:02d}", "datafmt": "csv"}
    if (record["method"] != "download" or not record["downloaded_at"]
            or record["requested_url"] != "https://rptsvr1.tea.texas.gov/cgi/sas/broker/"
            or parameters["http_method"] != "POST"
            or any(selection.get(key) != value for key, value in expected.items())
            or [value for key, value in controls if key == "var_type"] != ["N", "D", "R"]):
        raise ContractError("Unexpected TAPR isolated attendance group request")
    with store.verify_artifact(record["artifact"]["sha256"]).open(encoding="latin-1", newline="") as stream:
        labels, codes, *rows = csv.reader(stream, strict=True)
    if rows and rows[-1] and rows[-1][0].startswith("<HR><H1>This request completed with errors.</H1>"):
        # The exact receipt identifies this independent download and its trailing note.
        rows.pop()
    identity = ["REGION"] if scope == "region" else []
    if (len(codes) != len(set(codes)) or len(labels) != len(codes)
            or set(codes) != {*identity, *(field["code"] for field in fields)}
            or len(rows) != table.num_rows
            or any(len(row) != len(codes) for row in rows)):
        raise ContractError("TAPR isolated attendance group layout differs")
    for field in fields:
        position = codes.index(field["code"])
        if (labels[position] != field["label"]
                or [row[position] for row in rows] != table[f"attendance_raw_{field['field']}"].to_pylist()):
            raise ContractError(f"TAPR isolated group differs for {edition} {scope} {field['code']}")
    if identity and [row[codes.index("REGION")] for row in rows] != table["region_number"].to_pylist():
        raise ContractError("TAPR isolated attendance group ESC keys differ")
    return len(rows) * len(fields)


def _raw_receipt(configured, request, store: ProvenanceStore, *, edition: int, scope: str) -> str:
    if edition in ARCHIVE_EDITIONS:
        reference, = [item for item in configured.metadata.references if item.reference_id == "csv_headers"]
        acquisition, = reference.provenance_ids
    else:
        acquisition, = configured.metadata.provenance_ids
    original = store.read_record(acquisition)
    raw_sha = original["artifact"]["sha256"]
    if original["method"] != "download" or raw_sha != request.mapping["input_sha256"]:
        raise ContractError("TAPR attendance input differs from the reviewed acquisition")
    if edition in ARCHIVE_EDITIONS:
        params = original["parameters"]
        controls = params["form_controls"]
        selection = dict(controls)
        expected = {"prgopt": f"{edition}/tapr/tapr_download.sas", "year4": str(edition),
                    "year2": f"{edition % 100:02d}", "setpick": "GRAD", "sumlev": scope[0].upper()}
        if (original["requested_url"] != "https://rptsvr1.tea.texas.gov/cgi/sas/broker"
                or params["http_method"] != "POST" or len(selection) != len(controls)
                or any(selection.get(key) != value for key, value in expected.items())):
            raise ContractError("Legacy TAPR attendance requires the exact reviewed GRAD publisher request")
    return acquisition


def _projected_header(request, fields, *, edition: int, year: int) -> tuple[tuple[dict, ...], dict]:
    identity = tuple(field for field in request.mapping["fields"] if field["field"] == request.key_field)
    if len(identity) != int(request.key_field is not None):
        raise ContractError("TAPR attendance input identity does not match its reviewed scope")
    ordered = (*identity, *fields)
    projected: list[dict[str, Any]] = [
        {k: v for k, v in field.items() if k not in ("population", "measure", "publisher_field")}
        | {"position": i} for i, field in enumerate(ordered, 1)
    ]
    period = {"kind": "school_year", "start_year": year - 1, "end_year": year}
    table = {"table": attendance_table_name(edition, year), "metric_period": period, "fields": projected,
             "input_sha256": request.mapping["input_sha256"],
             "source_schema_sha256": source_schema_fingerprint(
                 [field["label"] for field in projected], [field["code"] for field in projected])}
    if edition in ARCHIVE_EDITIONS:
        table["layout"] = request.mapping["layout"]
    return ordered, table


def archive_export_contract(release: DataRelease, artifact: ArtifactRef) -> tuple[dict[str, int], dict[str, str]]:
    """Bind a reviewed archive projection to its exact raw aliases and CSV positions."""
    key = artifact.edition
    if not is_archive_attendance(key):
        raise ContractError("Original attendance headers require a reviewed TAPR archive projection")
    edition = int(key.edition)
    year = int(key.table.rsplit("_", 1)[1])
    request = _reviewed_request(Path("."), key.scope, edition=edition)
    fields = _attendance_fields(request, scope=key.scope, measurement_year=year)
    ordered, expected = _projected_header(request, fields, edition=edition, year=year)
    keys = [request.key_field] if request.key_field else []
    if (release.catalog._source_header_table(key) != expected
            or artifact.contract.get("column_support") != _support(fields, request.key_field)
            or artifact.contract["key_columns"] != keys
            or artifact.public_columns != tuple(field["field"] for field in ordered)):
        raise ContractError("TAPR archive header or raw column support differs from its source contract")
    return ({field["field"]: field["position"] for field in ordered},
            {field["field"]: f"attendance_raw_{field['field']}" for field in ordered})


def _scope_config(stage, target, store, witness_store, configured, request, scope, fields, *, edition, year):
    acquisition = _raw_receipt(configured, request, store, edition=edition, scope=scope)
    receipt = _WITNESSES[edition, scope]
    named = witness_store.read_record(receipt)
    references = []
    for item in configured.metadata.references:
        reference = item.to_dict()
        if item.path:
            raw = files("teadata").joinpath(item.path).read_bytes()
            if sha256(raw).hexdigest() != item.reviewed_sha256:
                raise ContractError("The original TAPR source reference differs from its reviewed hash")
            path = stage / f"{edition}-{scope}-{item.reference_id}-{Path(item.path).name}"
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
    group = _GROUP_WITNESSES.get((edition, scope))
    method = []
    if (edition, scope) in _LOCAL:
        method.append(("attendance_masking", "masking_methodology", "TAPR masking rules", _LEGACY_MASKING))
    if group:
        method.append(("attendance_group_witness", "source_notes", "independent TAPR attendance group download", group))
    if year == 2021:
        method.append(("remote_attendance_guidance", "methodology", "Texas remote attendance guidance", _REMOTE_GUIDANCE))
    for reference_id, role, title, record_id in method:
        record = witness_store.read_record(record_id)
        target.copy_record_from(witness_store, record_id)
        roots.add(record_id)
        references.append({"reference_id": reference_id, "role": role, "status": "available",
                           "title": f"{_school_year_label(year if record_id == _REMOTE_GUIDANCE else edition)} {title}",
                           "url": record["requested_url"], "reviewed_sha256": record["artifact"]["sha256"],
                           "provenance_ids": [record_id]})

    _, table = _projected_header(request, fields, edition=edition, year=year)
    crosswalk = {"schema_version": 2, "mapping_version": 1, "datasets": [
        {"dataset": configured.dataset, "edition": str(edition), "source_only": True,
         "tables": [table]}]}
    path = stage / f"{edition}-{scope}-attendance-crosswalk.json"
    path.write_text(canonical_json(crosswalk) + "\n", encoding="utf-8")
    schema_ref = target.record_acquisition(path, ResolvedDataset(
        f"reference:{configured.dataset}:attendance_projection", "reference", edition, edition, "",
        DatasetMetadata(title="Exact historical TAPR attendance field projection"),
    ))
    references.append({"reference_id": "attendance_projection", "role": "schema", "status": "available",
                       "path": path.name, "reviewed_sha256": sha256(path.read_bytes()).hexdigest(),
                       "provenance_ids": [schema_ref]})
    roots.add(schema_ref)
    metadata = configured.metadata.to_dict()
    metadata.update(period=table["metric_period"], title=f"{edition} TAPR published {_school_year_label(year)} attendance by {scope}",
                    notes=_scope_notes(edition, year),
                    identifiers=[request.key_field] if request.key_field else [], references=references,
                    value_policy=f"tapr_attendance_{edition}",
                    metrics={field["field"]: {"field": field["field"],
                             "unit": "percent" if field["measure"] == "percent" else "student_days"} for field in fields})
    body = {"path": str(request.path), "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": path.name}}}}
    return body, roots, acquisition



def _support(fields: tuple[dict, ...], key_field: str | None) -> dict:
    return {"fields": {
        field["field"]: {"raw": "attendance_raw_" + field["field"],
                         "status": "attendance_status_" + field["field"]} for field in fields},
        "context": ["attendance_source_record", *([f"attendance_raw_{key_field}"] if key_field else [])]}


def materialize_tapr_attendance(store: ProvenanceStore, *, witness_store: ProvenanceStore, output: Path,
                                expand_coverage: bool = False, archive_year: int | None = None) -> dict:
    """Publish a local immutable native candidate using the canonical source reader."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .analytical import write_leaf_artifact

    if archive_year is not None:
        if type(archive_year) is not int or archive_year not in ARCHIVE_EDITION_BY_YEAR:
            raise ContractError("Select a reviewed archival TAPR attendance measurement year")
        if expand_coverage:
            raise ContractError("Select either an archival measurement year or expanded TAPR coverage")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tapr-attendance-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        stage = scratch / "bundle"
        stage.mkdir()
        target = ProvenanceStore(stage / "provenance")
        stages = {}
        cohort = (_archive_cohort(ARCHIVE_EDITION_BY_YEAR[archive_year]) if archive_year is not None
                  else _EXPANSION if expand_coverage else _LOCAL)
        authority = load_config()
        for edition, scope in cohort:
            request = _reviewed_request(scratch, scope, edition=edition)
            year = _measurement_year(edition, archive_year)
            fields = _attendance_fields(request, scope=scope, measurement_year=year)
            configured = authority.resolve_dataset(request.dataset, edition, reader_profile="source")
            body, roots, acquisition = _scope_config(
                stage, target, store, witness_store, configured, request, scope, fields, edition=edition, year=year,
            )
            raw_sha = store.read_record(acquisition)["artifact"]["sha256"]
            copyfile(store.verify_artifact(raw_sha), request.path)
            stages[edition, scope] = request, fields, body, roots, acquisition

        configured_sources: dict[str, dict[str, Any]] = {}
        for (edition, _), (request, _, body, _, _) in stages.items():
            configured_sources.setdefault(request.dataset, {})[str(edition)] = body
        tokens = {
            "-1": {"status": "suppressed", "reason": "publisher_small_membership_days"},
            "": {"status": "missing", "reason": "publisher_blank"},
        }
        configuration = {"data_sources": configured_sources,
            "value_policies": {f"tapr_attendance_{edition}": _archive_policy() if edition in ARCHIVE_EDITIONS else {
                "reference_id": "masking" if expand_coverage else "attendance_masking",
                "tokens": tokens,
            } for edition in sorted({edition for edition, _ in cohort})}}
        config_bytes = (canonical_json(configuration) + "\n").encode()
        config = load_config_bytes(config_bytes, path=stage / "source-config.input")
        recorder = BuildRecorder(config, target)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow"),
                     "platform": platform.platform(), "architecture": platform.machine()}
        coverage = {}
        for (edition, scope), (request, fields, _, roots, acquisition) in stages.items():
            year = _measurement_year(edition, archive_year)
            source = config.resolve_dataset(request.dataset, edition, reader_profile="source")
            table = pa.Table.from_batches(attendance_batches(scratch, scope=scope, edition=edition, measurement_year=year))
            witness, identifier, rate, compared = _named_match(witness_store, scope, table, edition=edition, measurement_year=year)
            raw_sha = target.read_record(acquisition)["artifact"]["sha256"]
            grain = (f"one original publisher row per {request.key_field}"
                     if request.key_field else STATEWIDE_SINGLETON_GRAIN)
            key = EditionKey(request.dataset, str(edition), EditionKey.source_revision((raw_sha,)), scope,
                             attendance_table_name(edition, year), grain)
            keys = [request.key_field] if request.key_field else []
            recipe = {"operation": "tapr_original_attendance_projection", "measurement_school_year": year,
                      "source_columns": {field["field"]: field["position"] for field in fields}}
            contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=keys, rows=table.num_rows,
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
            label = f"{edition}/{scope}" if expand_coverage else scope
            coverage[label] = {"rows": table.num_rows, "triples": dict(statuses), "named_witness": witness,
                               "named_identifier": identifier, "named_rate": rate, "named_compared": compared}
            group_cells = _group_match(witness_store, edition, scope, table, fields)
            if group_cells:
                coverage[label]["isolated_group_cells"] = group_cells
            processing = target.record_processing(dataset=request.dataset, inputs=sorted(roots), outputs={"leaf": leaf},
                processor="teadata.native_tapr_attendance", code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation=coverage[label])
            ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, encoded, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=[acquisition])
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, offline=True)
        release.verify()
        periods = {"measurement_school_years": [2023, 2024]} if expand_coverage else {
            "measurement_school_year": 2024 if archive_year is None else archive_year}
        result = {"status": "TYPED_TAPR_ATTENDANCE_CANDIDATE", "manifest_sha256": release.manifest_sha256,
                  "build_id": release.build_id, **periods, "coverage": coverage}
        (stage / "MATERIALIZATION.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
        _install_candidate(stage, output)
        return result


def retained_tapr_attendance_evidence(release: DataRelease, store: ProvenanceStore) -> list[str]:
    """Return the verified original receipts and processing evidence."""
    return sorted(store.verify_record_closure([
        release.catalog.artifact_ref(identifier).processing_id for identifier in release.catalog.to_dict()["artifacts"]
    ]))


def qualify_tapr_attendance(release: DataRelease, store: ProvenanceStore) -> dict:
    """Replay one complete reviewed set of publisher editions and reports."""
    import pyarrow as pa

    if not release.offline:
        raise ContractError("Historical TAPR qualification requires the selected offline release")
    refs = [release.catalog.artifact_ref(identifier) for identifier in release.catalog.to_dict()["artifacts"]]
    cohort = {(ref.edition.edition, ref.edition.scope) for ref in refs}
    expanded = cohort == {(str(edition), scope) for edition, scope in _EXPANSION}
    local = cohort == {(str(edition), scope) for edition, scope in _LOCAL}
    names = {ref.edition.table for ref in refs}
    archive_year = next((
        year for year, edition in ARCHIVE_EDITION_BY_YEAR.items()
        if cohort == {(str(report), scope) for report, scope in _archive_cohort(edition)}
        and names == {attendance_table_name(edition, year)}
    ), None)
    if len(cohort) != len(refs) or not (expanded or local or archive_year is not None):
        raise ContractError("Historical TAPR attendance requires one complete reviewed edition and scope cohort")
    release.verify()
    coverage = {}
    with TemporaryDirectory(prefix="teadata-tapr-attendance-replay-") as directory:
        scratch = Path(directory)
        for ref in refs:
            key = ref.edition
            scope, edition = key.scope, int(key.edition)
            year = _measurement_year(edition, archive_year)
            source = _reviewed_request(scratch, scope, edition=edition)
            if ((key.dataset, key.table) != (source.dataset, attendance_table_name(edition, year))
                    or ref.contract["inputs"] != [source.mapping["input_sha256"]]):
                raise ContractError("Historical TAPR attendance leaf differs from its reviewed raw inputs")
            fields = _attendance_fields(source, scope=scope, measurement_year=year)
            names = tuple(field["field"] for field in fields)
            periods = release.catalog._field_periods(key, names)
            metadata = release.catalog.metadata(source.dataset, edition=key)
            records = store.verify_record_closure([ref.processing_id])
            processing = records[ref.processing_id]
            if (any((period.kind, period.start_year, period.end_year) != ("school_year", year - 1, year)
                    for period in periods.values())
                    or any(metadata.metrics[field["field"]].unit
                           != ("percent" if field["measure"] == "percent" else "student_days") for field in fields)
                    or ref.contract["column_support"] != _support(fields, source.key_field)
                    or processing["processor"] != "teadata.native_tapr_attendance"
                    or processing["code_version"] != ref.contract["producer"]["code_sha256"]):
                raise ContractError("Historical TAPR field periods, units, support or processing lineage differ")
            if archive_year is not None:
                configured = load_config().resolve_dataset(source.dataset, edition, reader_profile="source")
                original = _raw_receipt(configured, source, store, edition=edition, scope=scope)
                acquired = release.catalog.acquisitions(source.dataset, edition=key)
                recipe = processing["parameters"]["recipe"]
                context = {reference.reference_id: reference for reference in metadata.references}
                expected_refs = {reference.reference_id: reference for reference in configured.metadata.references}
                policy = ValuePolicy.from_dict({"policy_id": f"tapr_attendance_{edition}", **_archive_policy()})
                witness = context.get("attendance_witness")
                witness_receipt = _WITNESSES[edition, scope]
                archive_export_contract(release, ref)
                if ([item["record_id"] for item in acquired] != [original] or original not in records
                        or recipe.get("measurement_school_year") != year
                        or recipe.get("source_columns") != {field["field"]: field["position"] for field in fields}
                        or release.catalog.policy(source.dataset, edition=key) != policy
                        or any(ref_id not in context or context[ref_id].provenance_ids != reference.provenance_ids
                               or context[ref_id].reviewed_sha256 != reference.reviewed_sha256
                               or context[ref_id].role != ("source_notes" if reference.role == "schema" else reference.role)
                               for ref_id, reference in expected_refs.items())
                        or witness is None or witness.role != "source_notes" or witness.provenance_ids != (witness_receipt,)
                        or (edition == 2021 and metadata.notes != _scope_notes(edition, year))
                        or (year == 2021) != ("remote_attendance_guidance" in context)
                        or (year == 2021 and (context["remote_attendance_guidance"].provenance_ids != (_REMOTE_GUIDANCE,)
                                             or context["remote_attendance_guidance"].role != "methodology"))
                        or any(identifier not in records for reference in context.values() for identifier in reference.provenance_ids)):
                    raise ContractError("Legacy TAPR attendance receipt, source coordinates or methodology differ")
            copyfile(store.verify_artifact(source.mapping["input_sha256"]), source.path)
            expected = pa.Table.from_batches(attendance_batches(scratch, scope=scope, edition=edition, measurement_year=year))
            actual = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
            public = release.table(key).to_arrow().select(expected.column_names).replace_schema_metadata(None)
            if not actual.equals(expected) or not public.equals(expected):
                raise ContractError(f"Historical TAPR physical or public values, raw tokens or identities differ for {scope}")
            witness, identifier, rate, compared = _named_match(store, scope, actual, edition=edition, measurement_year=year)
            label = f"{edition}/{scope}" if expanded else scope
            coverage[label] = {"rows": actual.num_rows, "literal_cells": actual.num_rows * len(fields),
                               "witness": witness, "identifier": identifier, "rate": rate, "named_compared": compared}
            group_cells = _group_match(store, edition, scope, actual, fields)
            if group_cells:
                coverage[label]["isolated_group_cells"] = group_cells
    periods = {"measurement_school_years": [2023, 2024]} if expanded else {
        "measurement_school_year": 2024 if archive_year is None else archive_year}
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, **periods, "coverage": coverage}
