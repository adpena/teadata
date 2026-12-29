"""Exact decimal attendance observations from reviewed SOF workbooks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from enum import StrEnum
from hashlib import sha256
from importlib.resources import files
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter

from .analytical import write_leaf_artifact
from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DataPeriod, DatasetMetadata, EditionKey, ResolvedDataset
from .financial_leaves import NS, _literal_batch, _literal_token, _package, _sheet_frame, _xml
from .manifest import BuildRecorder, ContractError, canonical_json
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes


DATASET = "summary_of_finances_attendance"
RESOURCE = "methodologies/sof-attendance-47422.json"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_IDENTITIES = {"DISTRICT_ID": "district_number", "SOF_RUN_ID": "sof_run_id", "SCHOOLYEAR": "sof_school_year"}


class SOFAttendanceRevision(StrEnum):
    NOVEMBER_2026 = "47422"
    DECEMBER_FY2026 = "47422-december-2026"
    FY2027_PRELIMINARY = "47562"
    FY2026_NEAR_FINAL_47660 = "47660"
    FY2027_PRELIMINARY_47665 = "47665"

    @classmethod
    def latest(cls, year: int) -> SOFAttendanceRevision:
        """Select the latest retained recipient workbook by school year ending, even on hold."""
        try:
            return _LATEST[year]
        except KeyError as exc:
            raise ValueError(f"No SOF workbook for school year ending {year}. Choose {sorted(_LATEST)}.") from exc


# Publisher runs need not track workbook revisions or statewide publication order.
_LATEST = {2026: SOFAttendanceRevision.FY2026_NEAR_FINAL_47660,
           2027: SOFAttendanceRevision.FY2027_PRELIMINARY_47665}
# Pin each control independently of the moving latest selector. Historical replay
# must keep its own dictionary and same-run report after the next update.
_CONTROL_GRIDS = {
    SOFAttendanceRevision.FY2026_NEAR_FINAL_47660: (
        "8837339d9a974a1309232459fe68fed15f8acf8bde14e633ebffda75adf9feaa", "DEC 08, 2026", "NF"),
    SOFAttendanceRevision.FY2027_PRELIMINARY_47665: (
        "5920600b3ea3050b34343307ef960e069414c8ead944c74c3bb2a930960bde51", "DEC 10, 2026", "DPE"),
}


def _resource(revision: SOFAttendanceRevision) -> str:
    return f"methodologies/sof-attendance-{revision.value}.json"


def definition(revision: SOFAttendanceRevision = SOFAttendanceRevision.NOVEMBER_2026) -> dict[str, Any]:
    raw = files("teadata").joinpath(_resource(revision)).read_bytes()
    if revision in _CONTROL_GRIDS and sha256(raw).hexdigest() != _CONTROL_GRIDS[revision][0]:
        raise ContractError("SOF Line 1 workbook and statewide control contract differs")
    return json.loads(raw)


def _period(grid: dict[str, Any]) -> DataPeriod:
    year = grid.get("year", 2026)
    return DataPeriod("school_year", year - 1, year)


def exact_decimal(raw: str | None, *, precision: int, scale: int) -> Decimal | None:
    """Interpret an original numeric lexeme without rounding or binary conversion."""
    if raw is None:
        return None
    if not isinstance(raw, str) or _NUMBER.fullmatch(raw) is None:
        raise ContractError("SOF attendance requires a literal numeric token or an absent cell")
    try:
        value = Decimal(raw)
    except InvalidOperation as error:
        raise ContractError("Invalid SOF attendance decimal") from error
    if not value.is_finite():
        raise ContractError("SOF attendance requires a finite decimal")
    if (max(0, -int(value.as_tuple().exponent)) > scale
            or max(0, value.adjusted() + 1) > precision - scale):
        raise ContractError("SOF attendance exceeds its reviewed decimal precision or scale")
    return value


def read_sof_attendance(
    path: Path, *, revision: SOFAttendanceRevision = SOFAttendanceRevision.NOVEMBER_2026,
) -> dict[str, pa.Table]:
    """Replay only reviewed attendance fields from original OOXML cells."""
    grid = definition(revision)
    if sha256(path.read_bytes()).hexdigest() != grid["workbook_sha256"]:
        raise ContractError("SOF attendance requires the exact reviewed workbook for the selected revision")
    year = str(grid.get("year", 2026))
    result = {}
    identities = None
    with ZipFile(path) as archive:
        sheets, strings = _package(archive, literal=True)
        for name, selected in grid["tables"].items():
            header = _xml(archive, sheets[name], literal=True).find(NS + "sheetData/" + NS + "row")
            if header is None:
                raise ContractError("SOF attendance worksheet has no publisher header")
            codes = []
            for cell in header:
                code = _literal_token(cell, strings)
                if code is None and grid.get("max_columns") is not None:
                    continue
                if code is None:
                    raise ContractError("SOF attendance worksheet has an absent publisher header")
                codes.append(code)
            if any(codes.count(code) != 1 for code in (*_IDENTITIES, *selected["fields"])):
                raise ContractError("SOF attendance requires exactly one physical column per selected field")
            count, rows = _sheet_frame(archive, sheets[name], strings, header_row=1, codes=codes, literal=True,
                                       max_columns=grid.get("max_columns"))
            if count != grid["rows_per_table"]:
                raise ContractError("SOF attendance row count differs from the reviewed reporting roster")
            batch = _literal_batch(rows, strings, codes, 1, count)
            numbers = batch["DISTRICT_ID"].to_pylist()
            runs = batch["SOF_RUN_ID"].to_pylist()
            years = batch["SCHOOLYEAR"].to_pylist()
            if (any(not isinstance(number, str) or re.fullmatch(r"[0-9]{6}", number) is None for number in numbers)
                    or len(set(numbers)) != count or set(years) != {year}
                    or Counter(runs) != grid["row_run_counts"]):
                raise ContractError("SOF attendance identifier, year or row-run population differs")
            observed = dict(zip(numbers, runs, strict=True))
            if identities is not None and observed != identities:
                raise ContractError("SOF attendance tables disagree on LEA identifiers or row runs")
            identities = observed
            data = {field: batch[code] for code, field in _IDENTITIES.items()}
            data["financial_raw_district_number"] = batch["DISTRICT_ID"]
            if "estimate_code" in selected:
                estimate = batch["ESTIMATE_TYPE_CD"]
                if set(estimate.to_pylist()) != {selected["estimate_code"]}:
                    raise ContractError("SOF attendance LPE/DPE estimate code differs")
                data["sof_estimate_type_cd"] = estimate
            for code in selected["fields"]:
                field = name + "_" + code.lower()
                raw = batch[code].to_pylist()
                values = [exact_decimal(value, precision=selected["precision"], scale=selected["scale"]) for value in raw]
                data[field] = pa.array(values, type=pa.decimal128(selected["precision"], selected["scale"]))
                data["financial_raw_" + field] = pa.array(raw, type=pa.string())
                data["financial_status_" + field] = pa.array(["missing" if value is None else "observed" for value in raw])
                data["financial_scale_" + field] = pa.array(
                    [None if value is None else -int(value.as_tuple().exponent) for value in values], type=pa.int16())
                data["financial_column_" + field] = pa.repeat(pa.scalar(codes.index(code) + 1, type=pa.int16()), count)
            data["financial_source_sheet"] = pa.repeat(name, count)
            data["financial_source_row"] = pa.array(range(2, count + 2), type=pa.int32())
            data["sof_estimate_basis"] = pa.repeat(name.rsplit("_", 1)[1].upper(), count)
            result[name] = pa.table(data)
    for case in grid["literal_goldens"]:
        table = result[case["table"]]
        index = table["district_number"].to_pylist().index(case["district"])
        field = case["field"]
        column = table["financial_column_" + field][index].as_py()
        row = table["financial_source_row"][index].as_py()
        if (table["financial_raw_" + field][index].as_py() != case["raw"]
                or ("source_cell" in case and case["source_cell"] != f"{get_column_letter(column)}{row}")):
            raise ContractError("SOF attendance differs from the independently frozen literal source-cell golden")
    return result


@dataclass(frozen=True, slots=True)
class StatewideLineOne:
    """Direct Texas refined ADA, with both published column labels and tokens."""

    school_year_ending: int
    run: str
    stage: str
    last_update: str
    source: str
    observed_utc: str
    lpe_raw: str
    second_basis: str
    second_raw: str


def _statewide_line_one(report: dict, year: int, run: str, stage: str, update: str, second: str) -> StatewideLineOne:
    from .native_statewide_refined_ada import statewide_line_one_tokens

    lpe, other = statewide_line_one_tokens(report, run=run, year=year, update=update, status=stage, second=second)
    return StatewideLineOne(year, run, stage, update, report["source"], report["observed_utc"], lpe, second, other)


def _workbook_control(revision: SOFAttendanceRevision) -> StatewideLineOne:
    grid = definition(revision)
    _, update, second = _CONTROL_GRIDS[revision]
    return _statewide_line_one(grid["statewide_line_1"], grid["year"], revision.value,
                               grid["publisher_release_status"], update, second)


def latest_statewide_line_one(year: int) -> StatewideLineOne:
    """Latest retained direct Texas control for an open funding year, independent of recipient publication."""
    if year == 2027:
        return _workbook_control(SOFAttendanceRevision.FY2027_PRELIMINARY_47665)
    if year == 2026:
        raw = files("teadata").joinpath("reference_cases/sof-statewide-47680.json").read_bytes()
        if sha256(raw).hexdigest() != "5b0a0d748fbf3fbb01fda7e311b073a0b183f023c2b8e8669f4bed18b580ac93":
            raise ContractError("Statewide SOF Line 1 control differs for run 47680")
        return _statewide_line_one(json.loads(raw), year, "47680", "Near Final", "DEC 17, 2026", "NF")
    raise ValueError(f"No open statewide SOF control for school year ending {year}. Choose 2026 or 2027.")


def _single_recipient_matches(tables: dict[str, pa.Table], comparisons: dict) -> list[dict]:
    """Diagnostic only. Would removing the same observed row from both sums reproduce the printed totals?"""
    roster = None
    matches: dict[str, dict] = {}
    for sheet, comparison in comparisons.items():
        table = tables[sheet]
        numbers = table["district_number"].to_pylist()
        runs = dict(zip(numbers, table["sof_run_id"].to_pylist(), strict=True))
        if len(runs) != len(numbers) or (roster is not None and roster != runs):
            raise ContractError("SOF reconciliation requires unique matching district numbers and row runs")
        roster = runs
        field = sheet + "_ada_tot_refined"
        values = table[field]
        total = Decimal(comparison["recipient_sum"])
        target = Decimal(comparison["statewide_raw"].replace(",", ""))
        if len(values) - values.null_count < 2:
            continue
        for i, value in enumerate(values.to_pylist()):
            if value is None or (total - value).quantize(Decimal("0.001")) != target:
                continue
            number = numbers[i]
            entry = matches.setdefault(number, {"district_number": number, "row_run": runs[number]})
            col = get_column_letter(table["financial_column_" + field][i].as_py())
            entry[sheet] = {"cell": f"{col}{table['financial_source_row'][i].as_py()}",
                            "raw": table["financial_raw_" + field][i].as_py()}
    return [row for _, row in sorted(matches.items()) if comparisons.keys() <= row.keys()]


def _line_one_check(revision: SOFAttendanceRevision, tables: dict[str, pa.Table]) -> dict[str, Any]:
    """Compare only the matching report, without synthesizing a statewide observation."""
    if revision not in _CONTROL_GRIDS:
        return {}
    report = _workbook_control(revision)
    comparisons = {}
    differs = False
    with localcontext(Context(prec=38, rounding=ROUND_HALF_UP)):
        for sheet, basis, raw in (("inputs_lpe", "LPE", report.lpe_raw),
                                  ("inputs_dpe", report.second_basis, report.second_raw)):
            values = tables[sheet][sheet + "_ada_tot_refined"]
            total = pc.call_function("sum", [values]).as_py()
            if not isinstance(total, Decimal):
                raise ContractError(f"Missing exact SOF Line 1 observations for {sheet}")
            difference = total.quantize(Decimal("0.001")) - Decimal(raw.replace(",", ""))
            differs |= difference != 0
            comparisons[sheet] = {
                "rows": len(values), "missing": values.null_count,
                "zero": pc.call_function("sum", [pc.call_function("equal", [values, 0])]).as_py(),
                "recipient_sum": str(total), "statewide_basis": basis,
                "statewide_raw": raw, "difference_at_display_precision": str(difference),
            }
        matches = _single_recipient_matches(tables, comparisons) if differs else []
    control: dict[str, Any] = {
        "run": report.run, "school_year_ending": report.school_year_ending, "stage": report.stage,
        "source": report.source, "last_update": report.last_update, "observed_utc": report.observed_utc,
        "comparison": comparisons, "matches_at_display_precision": not differs,
    }
    if differs:
        control["single_recipient_matches"] = matches
        return {"status": "HOLD_SOF_RECONCILIATION", "line_1_reconciliation": control}
    return {"line_1_reconciliation": control}


def _original_dictionary(store: ProvenanceStore, grid: dict[str, Any], origin: dict[str, Any]) -> str:
    receipt = grid["dictionary_receipt"]
    record = store.verify_record_closure([receipt])[receipt]
    if (receipt != origin["receipt"] or record["method"] != "download"
            or record["source_metadata"]["version"] != grid["publication_run_id"]
            or record["artifact"]["sha256"] != grid["dictionary_sha256"]
            or record["artifact"]["size_bytes"] != origin["size_bytes"]
            or record["requested_url"] != origin["url"] or record["resolved_url"] != origin["resolved_url"]
            or record["downloaded_at"] != origin["retrieved_utc"]
            or record["response_headers"]["last-modified"] != origin["last_modified"]):
        raise ContractError("SOF dictionary download differs from the retained origin")
    return receipt


def _support(table: pa.Table, fields: list[str]) -> dict[str, Any]:
    return {"fields": {"district_number": {"raw": "financial_raw_district_number"}, **{
        field: {"raw": "financial_raw_" + field, "status": "financial_status_" + field,
                "auxiliary": ["financial_scale_" + field, "financial_column_" + field]} for field in fields}},
        "context": [name for name in ("financial_source_sheet", "financial_source_row", "sof_estimate_basis",
                                     "sof_estimate_type_cd") if name in table.column_names]}


def _configuration(store: ProvenanceStore, stage: Path, dictionary: Path, dictionary_origin: Path,
                   revision: SOFAttendanceRevision | None = None) -> tuple[bytes, str]:
    grid = definition() if revision is None else definition(revision)
    resource = RESOURCE if revision is None else _resource(revision)
    period = _period(grid)
    year = grid.get("year", 2026)
    edition = grid["edition"]
    run = grid.get("publication_run_id", edition)
    if sha256(dictionary.read_bytes()).hexdigest() != grid["dictionary_sha256"]:
        raise ContractError("SOF attendance dictionary differs from the reviewed exact-run dictionary")
    workbook = load_workbook(dictionary, read_only=True, data_only=False, keep_links=False)
    try:
        definitions = {row[0]: row[3] for row in workbook["Variable Listing"].values
                       if row[0] in grid["definitions"] and row[2] == "Num"}
        if definitions != grid["definitions"]:
            raise ContractError("SOF attendance selected definitions differ from the original dictionary")
        if grid.get("line_1_mapping"):
            mappings = [(row[0], row[1], row[5]) for row in workbook["Summary of Finance Reports"].values
                        if row[0] == "SOF with Variable Names" and row[5] == "ADA_TOT_REFINED"]
            if mappings != [("SOF with Variable Names", 1, "ADA_TOT_REFINED")]:
                raise ContractError("SOF dictionary must map refined ADA to Summary of Finances line 1")
    finally:
        workbook.close()
    origin_raw = dictionary_origin.read_bytes()
    if sha256(origin_raw).hexdigest() != grid["dictionary_origin_sha256"]:
        raise ContractError("SOF dictionary origin differs from its retained custody observation")
    origin = json.loads(origin_raw)
    if origin.get("sha256") != grid["dictionary_sha256"] or origin.get("size_bytes") != dictionary.stat().st_size:
        raise ContractError("SOF dictionary custody observation binds different bytes")
    origin_path = stage / "sof-dictionary-origin.json"
    origin_path.write_bytes(origin_raw)
    origin_id = store.record_acquisition(origin_path, ResolvedDataset("reference:sof_dictionary_origin", "reference",
        year, year, "", DatasetMetadata(title="Retained SOF dictionary download-custody observation")))
    references = []
    for identifier, title in ((grid["workbook_receipt"], f"Original run {run} publisher workbook"),
                              (grid["index_receipt"], f"Publisher run {run} {grid['publisher_release_status']} index")):
        record = store.read_record(identifier)
        references.append({"reference_id": "publisher_workbook" if identifier == grid["workbook_receipt"] else "publisher_index",
                           "role": "source_notes", "title": title, "status": "available", "url": record["requested_url"],
                           "reviewed_sha256": record["artifact"]["sha256"], "provenance_ids": [identifier]})
    if revision in _CONTROL_GRIDS:
        dictionary_id = _original_dictionary(store, grid, origin)
    else:
        downloaded_at = datetime.fromisoformat(origin["retrieved_utc"]) if origin.get("retrieved_utc") else None
        dictionary_id = store.record_acquisition(dictionary, ResolvedDataset("reference:sof_attendance_dictionary", "reference",
            year, year, "", DatasetMetadata(title=f"Retained original run {run} dictionary", version=run,
                source_url=origin["url"], notes="Local re-observation of exact retained bytes. The original download time "
                "is unrecorded; the custody observation time is not substituted for it." if downloaded_at is None else None)),
            downloaded_at=downloaded_at, requested_url=origin["url"] if downloaded_at else None,
            resolved_url=origin["resolved_url"] if downloaded_at else None,
            response_headers={"last-modified": origin["last_modified"]} if downloaded_at else None,
            parameters={"origin_observation_receipt": origin_id})
    references.append({"reference_id": "dictionary", "role": "data_dictionary", "status": "available",
                       "title": f"Original run {run} data dictionary", "reviewed_sha256": grid["dictionary_sha256"],
                       "url": origin["url"],
                       "provenance_ids": [dictionary_id]})
    references.append({"reference_id": "dictionary_origin", "role": "source_notes", "status": "available",
                       "title": "Original dictionary download-custody observation",
                       "path": origin_path.name, "reviewed_sha256": grid["dictionary_origin_sha256"],
                       "provenance_ids": [origin_id]})
    grid_path = stage / "sof-attendance-semantic-grid.json"
    grid_path.write_bytes(files("teadata").joinpath(resource).read_bytes())
    grid_id = store.record_acquisition(grid_path, ResolvedDataset("reference:sof_attendance_grid", "reference", year, year,
        "", DatasetMetadata(title="Reviewed exact SOF attendance semantic grid")))
    references.append({"reference_id": "semantic_grid", "role": "methodology", "status": "available",
                       "title": "SOF attendance field, period, estimate and precision contract",
                       "path": grid_path.name,
                       "reviewed_sha256": sha256(grid_path.read_bytes()).hexdigest(), "provenance_ids": [grid_id]})
    mappings = []
    metrics = {}
    for name, selection in grid["tables"].items():
        fields: list[dict[str, Any]] = []
        for code, field in _IDENTITIES.items():
            fields.append({"code": code, "label": code, "field": field, "disposition": "identity",
                           "dictionary_status": "not_applicable", "publisher_type": None, "publisher_description": None})
        for code in selection["fields"]:
            field = name + "_" + code.lower()
            fields.append({"code": code, "label": code, "field": field, "disposition": "fact",
                           "dictionary_status": "documented", "publisher_type": "Num",
                           "publisher_description": grid["definitions"][code]})
            metrics[field] = {"field": field, "unit": grid["unit"], "period": period.to_dict()}
        fields = [{"position": index, **field} for index, field in enumerate(fields, 1)]
        labels = [field["code"] for field in fields]
        identity = "code" if grid.get("line_1_mapping") else "position"
        mappings.append({"table": name, "header_identity": identity, "input_sha256": grid["workbook_sha256"],
                         "source_schema_sha256": source_schema_fingerprint(labels, labels),
                         "metric_period": period.to_dict(), "fields": fields})
    crosswalk = {"schema_version": 2, "mapping_version": 1, "datasets": [
        {"dataset": DATASET, "edition": grid["edition"], "source_only": True, "tables": mappings}]}
    schema = stage / "sof-attendance-crosswalk.json"
    schema.write_text(canonical_json(crosswalk) + "\n")
    schema_id = store.record_acquisition(schema, ResolvedDataset("reference:sof_attendance_crosswalk", "reference", year,
        year, "", DatasetMetadata(title="Exact selected SOF attendance crosswalk")))
    references.append({"reference_id": "schema", "role": "schema", "status": "available", "path": schema.name,
                       "reviewed_sha256": sha256(schema.read_bytes()).hexdigest(), "provenance_ids": [schema_id]})
    metadata = {"title": f"{year - 1}–{year % 100:02d} SOF attendance equivalents", "version": edition,
                "publisher": "Texas Education Agency", "period": period.to_dict(), "identifiers": ["district_number"],
                "metrics": metrics, "references": references,
                "notes": grid.get("notes", grid["unit_definition"] + " General adjusted refined ADA is entirely missing. "
                         "SSRA-specific adjusted ADA retains its distinct publisher definition. "
                         "The projection excludes every other finance field and worksheet."),
                "source_qualifiers": {"family": "sof", "publication_run_id": run,
                    "publisher_release_status": grid["publisher_release_status"], "reference_id": "publisher_index",
                    "row_run_column": "sof_run_id"}}
    raw_source = store.verify_artifact(grid["workbook_sha256"])
    workbook = store.read_record(grid["workbook_receipt"])
    workbook_date = None
    if grid.get("line_1_mapping"):
        if (workbook["method"] != "download" or workbook["artifact"]["sha256"] != grid["workbook_sha256"]
                or not workbook.get("requested_url") or not workbook.get("downloaded_at")):
            raise ContractError("SOF line 1 requires the original publisher workbook download receipt")
        workbook_date = datetime.fromisoformat(workbook["downloaded_at"])
        metadata["source_url"] = workbook["requested_url"]
        metadata["download_url"] = workbook["requested_url"]
    bound = store.record_acquisition(raw_source, ResolvedDataset(DATASET, "data_sources", year, year, "",
        DatasetMetadata.from_dict(metadata)), downloaded_at=workbook_date,
        requested_url=workbook["requested_url"] if workbook_date else None,
        resolved_url=workbook["resolved_url"] if workbook_date else None,
        response_headers=workbook["response_headers"] if workbook_date else None,
        parameters={"original_publisher_receipt": grid["workbook_receipt"]})
    metadata["provenance_ids"] = [bound]
    config = {"data_sources": {DATASET: {year: {"path": str(raw_source), "metadata": metadata,
              "reader": {"profiles": {"source": {"column_schema": schema.name}}}}}}}
    return (canonical_json(config) + "\n").encode(), bound


def materialize_sof_attendance(
    store: ProvenanceStore, *, dictionary: Path, dictionary_origin: Path, output: Path,
    revision: SOFAttendanceRevision = SOFAttendanceRevision.NOVEMBER_2026,
) -> dict[str, Any]:
    """Prepare a narrow exact-decimal child for reviewed normal-parent admission."""
    grid = definition(revision)
    year = grid.get("year", 2026)
    tables = read_sof_attendance(store.verify_artifact(grid["workbook_sha256"]), revision=revision)
    check = _line_one_check(revision, tables)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sof-attendance-", dir=output.parent) as directory:
        stage = Path(directory) / "bundle"
        stage.mkdir()
        config_bytes, acquisition = _configuration(store, stage, dictionary, dictionary_origin, revision)
        config_path = stage / "source-config.input"
        config_path.write_bytes(config_bytes)
        config = load_config_bytes(config_bytes, path=config_path)
        source = config.resolve_dataset(DATASET, year, exact=True, reader_profile="source")
        target = ProvenanceStore(stage / "provenance")
        roots = {acquisition, *(identifier for reference in source.metadata.references for identifier in reference.provenance_ids)}
        for identifier in sorted(roots):
            target.copy_record_from(store, identifier)
        config_id = target.record_acquisition(config_path, ResolvedDataset("reference:sof_attendance_config", "reference",
            year, year, "", DatasetMetadata(title="Exact SOF attendance source configuration")))
        recorder = BuildRecorder(config, target)
        toolchain = {"python": sys.version, "pyarrow": version("pyarrow"), "openpyxl": version("openpyxl"),
                     "platform": platform.platform(), "architecture": platform.machine()}
        editions = []
        for name, table in tables.items():
            key = EditionKey(DATASET, grid["edition"], EditionKey.source_revision((grid["workbook_sha256"],)),
                             "district", name, f"one publisher LEA row in worksheet {name}")
            fields = [name + "_" + code.lower() for code in grid["tables"][name]["fields"]]
            recipe = {"operation": "exact_sof_attendance", "worksheet": name, "raw_representation": "original_ooxml_numeric_token",
                      "decimal_precision": grid["tables"][name]["precision"], "decimal_scale": grid["tables"][name]["scale"]}
            contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=["district_number"], rows=table.num_rows,
                inputs=[grid["workbook_sha256"]], recipe=recipe, toolchain=toolchain, column_support=_support(table, fields))
            contract_bytes = canonical_json(contract)
            leaf = stage / (sha256(contract_bytes.encode()).hexdigest() + ".parquet")
            physical = write_leaf_artifact(leaf, table.to_batches(max_chunksize=512), contract=contract, batch_bytes=8 * 1024**2)
            if not pq.read_table(leaf).replace_schema_metadata(None).equals(table):
                raise ContractError("SOF exact-decimal Parquet readback differs")
            processing = target.record_processing(dataset=DATASET, inputs=[*sorted(roots), config_id], outputs={"leaf": leaf},
                processor="teadata.sof_attendance", code_version=recorder.processor_sha256,
                parameters={"leaf_contract_sha256": leaf.stem, "recipe": recipe, "toolchain": toolchain},
                validation={"exact_decimal_readback": True, "release_activation": False})
            ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, contract_bytes, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=[acquisition])
            editions.append(key.to_dict())
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, offline=True)
        release.verify()
        result = {"status": "PREPARED_SOF_ATTENDANCE", "manifest_sha256": release.manifest_sha256,
                  "build_id": release.build_id, "editions": editions, **check}
        (stage / "MATERIALIZATION.json").write_text(canonical_json(result) + "\n")
        _install_candidate(stage, output)
    return result


def retained_sof_evidence(release: DataRelease, store: ProvenanceStore) -> list[str]:
    return sorted(store.verify_record_closure([
        release.catalog.artifact_ref(identifier).processing_id for identifier in release.catalog.to_dict()["artifacts"]]))


def qualify_sof_attendance(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    """Replay the complete selected values, identity, precision and retained closure."""
    release.verify()
    refs = [release.catalog.artifact_ref(identifier) for identifier in release.catalog.to_dict()["artifacts"]]
    editions = {ref.edition.edition for ref in refs}
    if len(editions) != 1 or not release.offline:
        raise ContractError("SOF attendance requires one reviewed offline workbook revision")
    try:
        revision = SOFAttendanceRevision(editions.pop())
    except ValueError as error:
        raise ContractError("Unknown SOF attendance workbook revision") from error
    grid = definition(revision)
    period = _period(grid)
    expected = read_sof_attendance(store.verify_artifact(grid["workbook_sha256"]), revision=revision)
    if len(refs) != len(expected) or {ref.edition.table for ref in refs} != set(expected):
        raise ContractError("SOF attendance requires the exact reviewed offline worksheet set")
    for ref in refs:
        key = ref.edition
        metadata = release.catalog.metadata(DATASET, edition=key)
        records = store.verify_record_closure([ref.processing_id])
        record = records[ref.processing_id]
        fields = [key.table + "_" + code.lower() for code in grid["tables"][key.table]["fields"]]
        references = {reference.reference_id: reference for reference in metadata.references}
        qualifiers = metadata.source_qualifiers
        embedded = json.loads(release.catalog.edition_metadata_bytes(key.identity))["provenance"]
        if revision in _CONTROL_GRIDS:
            origin = json.loads(store.verify_artifact(grid["dictionary_origin_sha256"]).read_bytes())
            receipt = _original_dictionary(store, grid, origin)
            custody = references["dictionary_origin"]
            if (references["dictionary"].provenance_ids != (receipt,) or receipt not in records
                    or references["dictionary"].url != origin["url"]
                    or custody.reviewed_sha256 != grid["dictionary_origin_sha256"]
                    or len(custody.provenance_ids) != 1
                    or records[custody.provenance_ids[0]]["artifact"]["sha256"] != grid["dictionary_origin_sha256"]):
                raise ContractError("SOF dictionary and origin lineage differs")
        if grid.get("line_1_mapping"):
            workbook = records[grid["workbook_receipt"]]
            downloads = release.catalog.source_downloads(DATASET, edition=key)
            if (len(downloads) != 1 or metadata.source_url != workbook["requested_url"]
                    or metadata.download_url != workbook["requested_url"]
                    or downloads[0]["requested_url"] != workbook["requested_url"]
                    or downloads[0]["downloaded_at"] != workbook["downloaded_at"]
                    or downloads[0]["artifact"]["sha256"] != grid["workbook_sha256"]
                    or any(metadata.metrics[field].period != period for field in fields)
                    or qualifiers is None or qualifiers.reference_id != "publisher_index"
                    or qualifiers.row_run_column != "sof_run_id"
                    or references["publisher_workbook"].provenance_ids != (grid["workbook_receipt"],)
                    or references["publisher_index"].provenance_ids != (grid["index_receipt"],)):
                raise ContractError("SOF line 1 download provenance differs from the original workbook receipt")
        if (key.dataset != DATASET or key.edition != grid["edition"] or key.scope != "district" or metadata.period != period
                or key.revision_sha256 != EditionKey.source_revision((grid["workbook_sha256"],))
                or any(metadata.metrics[field].unit != grid["unit"] for field in fields)
                or qualifiers is None or qualifiers.publication_run_id != grid.get("publication_run_id", grid["edition"])
                or qualifiers.publisher_release_status != grid["publisher_release_status"]
                or record["processor"] != "teadata.sof_attendance"
                or record["code_version"] != ref.contract["producer"]["code_sha256"]
                or record["parameters"]["toolchain"] != ref.contract["producer"]["toolchain"]
                or ref.contract["inputs"] != [grid["workbook_sha256"]]
                or references["dictionary"].reviewed_sha256 != grid["dictionary_sha256"]
                or references["semantic_grid"].reviewed_sha256 != sha256(files("teadata").joinpath(_resource(revision)).read_bytes()).hexdigest()
                or records != embedded
                or ref.contract["column_support"] != _support(expected[key.table], fields)):
            raise ContractError("SOF attendance field, period, run, precision or lineage binding differs")
        physical = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
        public = release.table(key).to_arrow().select(expected[key.table].column_names).replace_schema_metadata(None)
        if not physical.equals(expected[key.table]) or not public.equals(expected[key.table]):
            raise ContractError("SOF attendance public/native rows differ from literal publisher replay")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "build_id": release.build_id, "tables": len(refs), "rows": len(refs) * grid["rows_per_table"],
            **_line_one_check(revision, expected)}
