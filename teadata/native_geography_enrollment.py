"""Prepare and replay TEA October public school enrollment by county and ESC."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import platform
import re
from shutil import which
from subprocess import check_output
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa

from .analytical import write_leaf_artifact
from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DataPeriod, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import BuildRecorder, ContractError, canonical_json, file_identity
from .native_acs_county_participation import _county_roster
from .native_state_enrollment import _count_column, _pdf_page
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes

COUNTY = "peims_county_october_enrollment"
ESC = "tea_esc_october_enrollment"
FIELD = "public_school_enrollment_count"
TABLE = "october_enrollment"
_ESC_REPORTS = {
    "2012-13": (18, 5, 2003, 2013),
    "2015-16": (18, 5, 2006, 2016),
    "2025-26": (22, 4, 2016, 2026),
}
_STATE_REPORT = "esc-2025-26.pdf"
_ROSTER = "census-geography.txt"
_POPULATION = "Texas public school students enrolled on the last Friday in October."


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


@dataclass(frozen=True, slots=True)
class ProjectedMetric:
    field: str
    code: str
    label: str
    unit: str
    publisher_type: str


@dataclass(frozen=True, slots=True)
class Projection:
    dataset: str
    scope: str
    year: int
    names: tuple[str, ...]
    identifiers: str
    title: str
    notes: str
    table: pa.Table
    field: str = FIELD
    publisher_code: str = ""
    unit: str = "count"
    publisher_run: str = ""
    publisher_status: str = ""
    table_name: str = TABLE
    operation: str = ""
    metrics: tuple[ProjectedMetric, ...] = ()
    evidence: dict[str, Any] | None = None

    def recipe(self) -> dict[str, Any]:
        is_ada = any(metric.unit == "attendance_equivalent" for metric in self.metric_specs)
        operation = self.operation or ("read_statewide_sof_line_1" if is_ada else "reconcile_tea_october_enrollment")
        result: dict[str, Any] = {"operation": operation, "scope": self.scope, "period_end": self.year,
                                  "population": "Texas funding attendance equivalents" if is_ada else _POPULATION}
        if self.evidence is not None:
            result["evidence"] = self.evidence
        return result

    @property
    def metric_specs(self) -> tuple[ProjectedMetric, ...]:
        if self.metrics:
            return self.metrics
        label = "Refined Average Daily Attendance (ADA)" if self.publisher_run else "October public school enrollment"
        code = self.publisher_code or ("ENROLLMENT" if self.scope == "county" else "Number")
        return (ProjectedMetric(self.field, code, label, self.unit, "decimal" if self.publisher_run else "integer"),)


def _registry(*, historical: bool = False) -> dict[str, Any]:
    name = "historical_enrollment" if historical else "geography_enrollment"
    return json.loads(files("teadata").joinpath(f"reference_cases/{name}.json").read_bytes())["inputs"]


def _school_year(year: int) -> str:
    return f"{year-1}-{year%100:02d}"


def _table(identifiers, codes, names, counts, raw, records, coordinates) -> pa.Table:
    columns = {identifiers: pa.array(codes, type=pa.string())}
    if names is not None:
        columns["county_name"] = pa.array(names, type=pa.string())
    columns.update({
        FIELD: pa.array(counts, type=pa.int64()),
        FIELD + "_raw": pa.array(raw, type=pa.string()),
        FIELD + "_status": pa.array(["observed"] * len(codes), type=pa.string()),
        "publisher_record": pa.array(records, type=pa.int64()),
        "publisher_locator": pa.array(coordinates, type=pa.string()),
    })
    return pa.table(columns)


def _county_components(path: Path, year: int, grouping: str) -> Counter[tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        preamble = [next(rows, []) for _ in range(5)]
        _require(preamble[2] == [f"PEIMS Student Enrollment Data for {year-1}-{year}"]
                 and preamble[4] == ["YEAR", "REGION", "COUNTY NAME", grouping, "ENROLLMENT"],
                 f"Unexpected {grouping.lower()} county report header in {year}.")
        result: Counter[tuple[str, str]] = Counter()
        seen = set()
        for row in rows:
            if not row:
                continue
            _require(len(row) == 5, f"Unexpected county report row width in {year}.")
            label, region, county, group, token = row
            cell = (region, county, group)
            _require(label == f"{year-1}-{year}" and region in {f"{number:02d}" for number in range(1, 21)}
                     and county.endswith(" COUNTY") and group != "" and cell not in seen
                     and re.fullmatch(r"[0-9]+", token) is not None,
                     f"Invalid or masked {grouping.lower()} county cell in {year}.")
            seen.add(cell)
            result[region, county] += int(token)
    return result


def _county_projection(paths: dict[str, Path], roster: dict[str, str], year: int, state_count: int) -> Projection:
    ethnicity_name, gender_name = f"county-ethnicity-{year}.csv", f"county-gender-{year}.csv"
    ethnicity = _county_components(paths[ethnicity_name], year, "ETHNICITY")
    gender = _county_components(paths[gender_name], year, "GENDER")
    _require(dict(ethnicity) == dict(gender), f"County and ESC components disagree across PEIMS tabulations in {year}.")
    counts: Counter[str] = Counter()
    for (_, name), count in ethnicity.items():
        counts[name] += count
    _require(counts.keys() == roster.keys() - {"LOVING COUNTY"} and sum(counts.values()) == state_count,
             f"County coverage or publisher statewide headcount differs in {year}.")
    ordered = sorted(counts, key=roster.__getitem__)
    names = [name.title() for name in ordered]
    codes = [roster[name] for name in ordered]
    table = _table("county_fips", codes, names, [counts[name] for name in ordered], [None] * len(codes),
                   [None] * len(codes), [f"{name}, all reporting ESC components" for name in ordered])
    return Projection(COUNTY, "county", year, (ethnicity_name, gender_name, _ROSTER, _STATE_REPORT), "county_fips",
                      "PEIMS October enrollment by reporting county", _POPULATION + " Within each county, the same "
                      "ESC component totals were verified in the ethnicity and gender reports. Loving County is "
                      "missing from the publisher tables. County codes come from the Census FIPS reference.", table)


def _esc_cells(path: Path, report: str, tool: str) -> dict[tuple[int, int], tuple[str, str, int]]:
    table, width, first, last = _ESC_REPORTS[report]
    text = check_output([tool, "-layout", "-enc", "UTF-8", str(path), "-"], encoding="utf-8", timeout=40)
    cells: dict[tuple[int, int], tuple[str, str, int]] = {}
    locations: set[int] = set()
    for page, section in enumerate(text.split("\f"), 1):
        if not re.search(rf"^Table {table}(?: \(continued\))?$", section, re.M):
            continue
        pattern = r"^Year[ \t]+\(N\).+$" if width == 4 else r"^Year[ \t]+Number[ \t]+Percent.+$"
        sections = re.split(pattern, section, flags=re.M)
        for preceding, block in zip(sections[:-1], sections[1:], strict=True):
            header = preceding.splitlines()[-4:]
            if width == 4:
                labels = sorted((match.start(), int(match[1])) for line in header
                                for match in re.finditer(r"\bRegion (\d{1,2})\b", line))
                columns = tuple(region for _, region in labels)
                regions = columns[::2]
                _require(len(columns) == width * 2 and regions == columns[1::2],
                         f"Unpaired modern ESC region headings on PDF page {page}.")
            else:
                regions = tuple(map(int, re.findall(r"\b(\d{1,2})\s+[–-]\s+(?=[A-Za-z])", header[-1])))
            _require(len(regions) == len(set(regions)) == width and not locations.intersection(regions)
                     and all(1 <= region <= 20 for region in regions),
                     f"Unexpected ESC region headings on PDF page {page}.")
            locations.update(regions)
            years = set()
            for line in block.splitlines():
                fields = line.split()
                if not fields or not re.fullmatch(r"20\d\d-\d\d", fields[0]):
                    continue
                year = int(fields[0][:4]) + 1
                _require(fields[0] == _school_year(year) and year not in years and len(fields) == 1 + width * 2,
                         f"Unexpected ESC enrollment row on PDF page {page}.")
                years.add(year)
                for offset, region in enumerate(regions):
                    index = (year, region)
                    cells[index] = (fields[1 + offset * 2], fields[2 + offset * 2], page)
            _require(years == set(range(first, last + 1)), f"Incomplete ESC table block in {report}.")
    _require(locations == set(range(1, 21)) and len(cells) == 220, f"Unexpected ESC coverage for report {report}.")
    return cells


def _replay(paths: dict[str, Path]) -> tuple[Projection, ...]:
    tool = which("pdftotext")
    if not tool:
        raise ContractError("Enrollment source replay requires Poppler pdftotext.")
    state = _count_column(_pdf_page(tool, paths[_STATE_REPORT], 18), 2, 1988)
    state_counts = {year: int(count.replace(",", "")) for year, count in state.items()}
    roster = {name.removesuffix(", Texas").upper(): code[-5:]
              for code, name in _county_roster(paths[_ROSTER], 2024).items()}
    _require(len(roster) == 254 and all(name.endswith(" COUNTY") for name in roster), "Invalid county FIPS reference.")
    result = [_county_projection(paths, roster, year, state_counts[year]) for year in range(2019, 2027)]
    cells: dict[tuple[int, int], tuple[str, str, int, str]] = {}
    overlaps = 0
    for report in _ESC_REPORTS:
        for key, (count, share, page) in _esc_cells(paths[f"esc-{report}.pdf"], report, tool).items():
            if key in cells:
                _require(cells[key][0] == count, f"Overlapping ESC editions disagree for {key}.")
                overlaps += 1
            cells[key] = count, share, page, report
    _require(overlaps == 180 and len(cells) == 480, "ESC report overlap or combined coverage changed.")
    for year in range(2003, 2027):
        entries = [cells[year, region] for region in range(1, 21)]
        reports = {cell[3] for cell in entries}
        _require(len(reports) == 1, f"ESC year {year} combines report editions.")
        report, = reports
        counts = [int(cell[0].replace(",", "")) for cell in entries]
        _require(sum(counts) == state_counts[year], f"ESC entries disagree with published Texas total for {year}.")
        _require(all((Decimal(100 * count) / state_counts[year]).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                     == Decimal(cell[1]) for count, cell in zip(counts, entries, strict=True)),
                 f"ESC shares disagree with published figures for {year}.")
        table_id = _ESC_REPORTS[report][0]
        table = _table("region_number", [f"{i:02d}" for i in range(1, 21)], None, counts, [cell[0] for cell in entries],
                       [cell[2] for cell in entries],
                       [f"Table {table_id}, PDF page {cell[2]}, ESC {region}, {_school_year(year)}, Number"
                        for region, cell in enumerate(entries, 1)])
        names = tuple(dict.fromkeys((f"esc-{report}.pdf", _STATE_REPORT)))
        result.append(Projection(ESC, "region", year, names, "region_number",
            f"Enrollment in Texas Public Schools, {report}, Table {table_id}",
            _POPULATION + f" The original {report} edition publishes enrollment for the districts served by each ESC.",
            table))
    return tuple(result)


def _inputs(root: Path, records: dict[str, Any]) -> dict[str, Path]:
    paths = {name: root / name for name in records}
    for name, path in paths.items():
        identity = file_identity(path)
        spec = records[name]
        _require(identity["sha256"] == spec["sha256"] and identity["size_bytes"] == spec["bytes"],
                 f"Publisher source bytes differ from the reviewed enrollment input {name}.")
    return paths


def _metadata(spec: Projection, period: DataPeriod, registry: dict, inputs: tuple[str, ...]) -> dict:
    publisher_url = registry[spec.names[0]]["url"]
    result = {
        "title": spec.title, "publisher": "Texas Education Agency", "source_url": publisher_url,
        "version": str(spec.year), "period": period.to_dict(), "notes": spec.notes,
        "metrics": {metric.field: {"field": metric.field, "period": period.to_dict(), "unit": metric.unit}
                    for metric in spec.metric_specs},
        "references": [{"reference_id": f"input_{i}", "role": "source_notes", "url": registry[name]["url"],
                        "reviewed_sha256": registry[name]["sha256"], "provenance_ids": [receipt]}
                       for i, (name, receipt) in enumerate(zip(spec.names, inputs, strict=True), 1)],
    }
    if spec.publisher_run:
        result["source_qualifiers"] = {"family": "sof", "publication_run_id": spec.publisher_run,
            "publisher_release_status": spec.publisher_status, "reference_id": "input_1"}
    return result


def _projections(paths: dict[str, Path], *, historical: bool) -> tuple[Projection, ...]:
    if historical:
        from .native_historical_enrollment import replay_historical_enrollment

        from .native_statewide_refined_ada import replay_statewide_refined_ada

        return (*replay_historical_enrollment(paths), *replay_statewide_refined_ada(paths))
    return _replay(paths)


def prepare_geography_enrollment(inputs: Path, output: Path, *, historical: bool = False) -> Path:
    """Materialize one sealed child from exact publisher inputs."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    registry = _registry(historical=historical)
    paths = _inputs(inputs, registry)
    return prepare_projection_bundle(paths, output, registry, _projections(paths, historical=historical),
                                     publisher_replay=historical)


def prepare_projection_bundle(
    paths: dict[str, Path], output: Path, registry: dict[str, Any], reviews: tuple[Projection, ...],
    *, publisher_replay: bool, evidence_store: ProvenanceStore | None = None,
    crosswalk_source: str = "geography_enrollment", crosswalk_title: str = "Geography enrollment field crosswalk",
) -> Path:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".geography-enrollment-", dir=output.parent) as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        records: dict = {}
        config_data: dict = {}
        schemas: list[dict] = []
        crosswalk = stage / f"{crosswalk_source.replace('_', '-')}-columns.json"
        for projection in reviews:
            dataset, year = projection.dataset, projection.year
            names = projection.names
            period = DataPeriod("school_year", year - 1, year)
            acquired = []
            for name in names:
                info = registry[name]
                lineage = ()
                observed = {}
                if evidence_store is not None:
                    receipt = info["receipt"]
                    target_record = evidence_store.read_record(receipt)
                    _require(target_record["artifact"]["sha256"] == info["sha256"],
                             "Projection source differs from its original acquisition receipt.")
                    store.copy_record_from(evidence_store, receipt)
                    lineage = (receipt,)
                    observed = {key: target_record.get(key) for key in ("requested_url", "resolved_url", "response_headers")}
                when = datetime.fromisoformat(info["downloaded_at"]) if info.get("downloaded_at") else None
                descriptor = ResolvedDataset(dataset, "data", year, year, "", DatasetMetadata(
                    title=projection.title, publisher="Texas Education Agency", version=str(year), source_url=info["url"],
                    provenance_ids=lineage))
                acquired.append(store.record_acquisition(paths[name], descriptor, downloaded_at=when,
                    requested_url=observed.get("requested_url", info["url"]) if when else None,
                    resolved_url=observed.get("resolved_url", info.get("resolved_url")) if when else None,
                    response_headers=observed.get("response_headers") if when else None,
                    parameters=info.get("parameters")))
            acquisition_ids = tuple(acquired)
            digests = [registry[name]["sha256"] for name in names]
            records[dataset, year] = acquisition_ids, digests
            metrics = projection.metric_specs
            schemas.append({"dataset": dataset, "edition": str(year), "source_only": True, "tables": [{
                "table": projection.table_name, "metric_period": period.to_dict(), "input_sha256s": digests,
                "source_schema_sha256": source_schema_fingerprint([metric.label for metric in metrics],
                                                                   [metric.code for metric in metrics]),
                "fields": [{"code": metric.code, "label": metric.label, "field": metric.field,
                            "position": position, "disposition": "fact",
                            "dictionary_status": "documented", "publisher_type": metric.publisher_type,
                            "publisher_description": metric.label} for position, metric in enumerate(metrics, 1)],
            }]})
            config_data.setdefault(dataset, {})[str(year)] = {
                "path": "provenance/objects/" + digests[0],
                "metadata": _metadata(projection, period, registry, acquisition_ids),
                "reader": {"profiles": {"source": {"column_schema": crosswalk.name}}},
            }
        crosswalk.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": schemas})+"\n")
        crosswalk_id = store.record_acquisition(crosswalk, ResolvedDataset(
            f"reference:{crosswalk_source}_crosswalk", "reference", 2026, 2026, "",
            DatasetMetadata(title=crosswalk_title)))
        reference = {"reference_id": "field_crosswalk", "role": "schema", "path": crosswalk.name,
                     "reviewed_sha256": file_identity(crosswalk)["sha256"], "provenance_ids": [crosswalk_id]}
        for editions in config_data.values():
            for edition in editions.values():
                edition["metadata"]["references"].append(reference)
        cfg = load_config_bytes(canonical_json({"year_min": 2003, "data_sources": config_data}).encode(),
                                path=stage / "source-config.json")
        recorder = BuildRecorder(cfg, store)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        for projection in reviews:
            dataset, year, table = projection.dataset, projection.year, projection.table
            source = cfg.resolve_dataset(dataset, year, exact=True, reader_profile="source")
            acquired, digests = records[dataset, year]
            key = EditionKey(dataset, str(year), EditionKey.source_revision(tuple(digests)), projection.scope, projection.table_name,
                             f"one row per {projection.identifiers}")
            recipe = projection.recipe()
            fields = {metric.field: {"raw": metric.field + "_raw",
                       **({"status": metric.field + "_status"} if metric.unit != "text" else {})}
                      for metric in projection.metric_specs}
            consumed = {*fields, *(column for support in fields.values() for column in support.values())}
            support = {"fields": fields, "context": [column for column in table.column_names if column not in consumed]}
            declared = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=[projection.identifiers], rows=table.num_rows, inputs=digests,
                recipe=recipe, toolchain=toolchain, column_support=support)
            contract = canonical_json(declared)
            leaf = stage / (sha256(contract.encode()).hexdigest() + ".parquet")
            artifact = write_leaf_artifact(leaf, table.to_batches(), contract=declared, batch_bytes=2**20)
            receipt = store.record_processing(dataset=dataset, inputs=[*acquired, crosswalk_id], outputs={"leaf": leaf},
                processor=__name__, code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation={"publisher_replay" if publisher_replay else "state_reconciliation": True,
                            "rows": table.num_rows})
            ref = ArtifactRef(key, artifact["sha256"], artifact["size_bytes"], leaf.name, contract, receipt, "leaf")
            recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=acquired)
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, offline=True)
        release.verify()
        _install_candidate(stage, output)
    return output / "release.json"


def retained_geography_enrollment(release: DataRelease, store: ProvenanceStore) -> list[str]:
    return sorted(store.verify_record_closure([
        release.catalog.artifact_ref(key).processing_id for key in release.catalog.to_dict()["artifacts"]]))


def qualify_geography_enrollment(
    release: DataRelease, store: ProvenanceStore, *, historical: bool = False,
) -> dict[str, Any]:
    """Replay the inputs and confirm each result and provenance route."""
    _require(release.offline, "Select an offline geography enrollment release.")
    registry = _registry(historical=historical)
    paths = {name: store.verify_artifact(source["sha256"]) for name, source in registry.items()}
    return qualify_projection_bundle(release, store, registry, _projections(paths, historical=historical),
                                     publisher_replay=historical)


def qualify_projection_bundle(
    release: DataRelease, store: ProvenanceStore, registry: dict[str, Any], projections: tuple[Projection, ...],
    *, publisher_replay: bool,
) -> dict[str, Any]:
    _require(release.offline, "Select an offline projection release.")
    physical = release.verify()
    artifacts = [release.catalog.artifact_ref(key) for key in release.catalog.to_dict()["artifacts"]]
    refs = {(ref.edition.dataset, int(ref.edition.edition)): ref for ref in artifacts}
    _require(len(physical) == len(refs) == len(projections), "Geography enrollment edition coverage changed.")
    for spec in projections:
        ref = refs.get((spec.dataset, spec.year))
        if ref is None:
            raise ContractError("Geography enrollment is missing a reviewed edition.")
        if spec.evidence is not None:
            _require(ref.contract["recipe_sha256"] == sha256(canonical_json(spec.recipe()).encode()).hexdigest(),
                     "Projection layout or control witness differs from reviewed evidence.")
        view = release.table(ref.edition)
        original = view.provenance().to_dict()
        inputs = [registry[name]["sha256"] for name in spec.names]
        receipts = original["edition_acquisitions"]
        if publisher_replay:
            source = original["source"]
            expected = _metadata(spec, DataPeriod("school_year", spec.year - 1, spec.year), registry,
                                 tuple("" for _ in spec.names))
            references = {item["reference_id"]: item for item in source["references"]}
            record_digests = {item["record_id"]: item["artifact_sha256"] for item in receipts}
            for item in expected["references"]:
                actual = references.get(item["reference_id"], {})
                digest = item["reviewed_sha256"]
                _require(actual.get("reviewed_sha256") == digest and actual.get("url") == item["url"]
                         and [record_digests.get(key) for key in actual.get("provenance_ids", [])] == [digest],
                         "Retained publisher reference differs from the exact replayed source.")
            _require(source["title"] == spec.title and source.get("notes") == spec.notes
                     and source.get("qualifiers") == expected.get("source_qualifiers")
                     and source.get("url") == expected["source_url"],
                     "Retained publisher title, method or estimate basis differs from source replay.")
        _require(ref.edition.scope == spec.scope and ref.edition.table == spec.table_name
                 and ref.contract["inputs"] == inputs
                 and sorted(entry["artifact_sha256"] for entry in receipts) == sorted(inputs)
                 and original["source"]["report_period"] == DataPeriod("school_year",spec.year-1,spec.year).to_dict(),
                 "Geography enrollment edition bindings differ from reviewed inputs.")
        _require(view.to_arrow().select(spec.table.column_names).replace_schema_metadata(None).equals(spec.table),
                 "Geography enrollment native values differ from publisher replay.")
    retained_geography_enrollment(release, store)
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, "build_id": release.build_id,
            **{f"{scope}_rows": sum(spec.table.num_rows for spec in projections if spec.scope == scope)
               for scope in sorted({spec.scope for spec in projections})},
            "editions": len(projections)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    manifest = prepare_geography_enrollment(args.inputs.resolve(), args.output.resolve(), historical=args.historical)
    print(canonical_json(file_identity(manifest)))


if __name__ == "__main__":
    main()
