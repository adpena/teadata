"""Build the Texas county ACS participation table from reviewed Census inputs."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DataPeriod, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import BuildRecorder, canonical_json, file_identity
from .native_acs_school_participation import AGES, _CENSUS, _label, _require
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes

if TYPE_CHECKING:
    import pyarrow as pa

DATASET = "acs_county_school_participation"
TABLE = "school_enrollment_ages_5_to_17"
YEARS = (2019, 2024)
_GEOGRAPHY_FORMAT = {
    2019: (",", "cp1252", "DADSID"),
    2024: ("|", "utf-8-sig", "GEO_ID"),
}
_TEXAS = "0400000US48"
_COUNTY = "0500000US"
_SEXES = ("Male", "Female")
_CATEGORIES = ("Enrolled in public school", "Enrolled in private school", "Not enrolled in school")
_AGE_LINES = (4, 5, 6, 28, 29, 30)
_AGE_CODES = tuple(f"B01001_E{line:03d}" for line in _AGE_LINES)
_NOTES = (
    "American Community Survey five-year estimates for county residents ages 5 to 17. "
    "Public school includes public charter schools. Private school includes reported home schooling. "
    "The share uses the public school estimates and all three enrollment categories for the same age range. "
    "Individual cells have 90% margins of error. A confidence interval for the derived share is unavailable. "
    "Assess changes using nonoverlapping five-year windows."
)


def _registry() -> dict:
    return json.loads(files("teadata").joinpath("reference_cases/acs_county_participation.json").read_bytes())


def reviewed_county_participation(pin: str) -> bool:
    return any(entry.get("manifest_sha256") == pin for entry in _registry().values())


@dataclass(frozen=True, slots=True)
class _Field:
    line: int
    label: str
    kind: str

    @property
    def code(self) -> str:
        return f"B14003_{self.kind}{self.line:03d}"

    @property
    def name(self) -> str:
        return f"b14003_{self.line:03d}{self.kind.lower()}"


def _fields(paths: dict[str, Path]) -> tuple[_Field, ...]:
    detailed = json.loads(paths["B14003.json"].read_bytes())["variables"]
    age_table = json.loads(paths["B01001.json"].read_bytes())["variables"]
    fields = []
    for line, (sex, age) in zip(_AGE_LINES, ((sex, age) for sex in _SEXES for age in AGES), strict=True):
        age_code = f"B01001_{line:03d}E"
        age_label = age_table[age_code]["label"].split("!!")
        _require(list(map(_label, age_label)) == ["estimate", "total", sex.casefold(), age],
                 f"Census age dictionary changed for {age_code}")
    for sex_index, sex in enumerate(_SEXES):
        for start, category in zip((5, 14, 23), _CATEGORIES, strict=True):
            for age_index, age in enumerate(AGES):
                line = start + 28 * sex_index + age_index
                for kind, qualifier in (("E", "Estimate"), ("M", "Margin of Error")):
                    code = f"B14003_{line:03d}{kind}"
                    segments = detailed[code]["label"].split("!!")
                    _require(list(map(_label, segments)) == list(map(_label, (qualifier, "Total", sex, category, age))),
                             f"Census school enrollment dictionary changed for {code}")
                    fields.append(_Field(line, ", ".join((sex, category, age, qualifier)), kind))
    return tuple(fields)


def _county_roster(path: Path, year: int) -> dict[str, str]:
    counties = {}
    delimiter, encoding, source_column = _GEOGRAPHY_FORMAT[year]
    with path.open(encoding=encoding, newline="") as stream:
        for row in csv.DictReader(stream, delimiter=delimiter):
            if (row["STATE"], row["SUMLEVEL"], row["COMPONENT"]) != ("48", "050", "00"):
                continue
            fips = "48" + row["COUNTY"]
            geo_id = _COUNTY + fips
            _require(fips.isascii() and fips.isdecimal() and len(fips) == 5
                     and row[source_column] == geo_id and geo_id not in counties and bool(row["NAME"]),
                     f"Invalid or repeated Texas ACS county geography {geo_id}")
            counties[geo_id] = row["NAME"]
    _require(len(counties) == 254, "Census county roster must cover all 254 Texas counties")
    return counties


def _selected_rows(path: Path, columns: tuple[str, ...], geographies: set[str]) -> dict[str, tuple[int, tuple[str, ...]]]:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(stream).rstrip("\r\n").split("|")
        _require(header[0] == "GEO_ID" and len(header) == len(set(header)), f"Invalid Census header in {path.name}")
        positions = tuple(header.index(column) for column in columns)
        for record, line in enumerate(stream, 2):
            geo_id = line.partition("|")[0]
            if geo_id not in geographies:
                _require(not geo_id.startswith(_COUNTY + "48"), f"Unrecognized Texas county {geo_id}")
                continue
            cells = line.rstrip("\r\n").split("|")
            _require(geo_id not in rows and len(cells) == len(header), f"Invalid Census row for {geo_id}")
            tokens = tuple(cells[index] for index in positions)
            _require(all(token.isascii() and token.isdecimal() for token in tokens),
                     f"Unrecognized Census cell in {path.name} for {geo_id}")
            rows[geo_id] = record, tokens
    _require(rows.keys() == geographies, f"Texas Census roster mismatch in {path.name}")
    return rows


def _replay(paths: dict[str, Path], year: int) -> tuple[tuple[_Field, ...], pa.Table]:
    import pyarrow as pa

    counties = _county_roster(paths["geography"], year)
    geographies = {*counties, _TEXAS}
    fields = _fields(paths)
    source = _selected_rows(paths["B14003.dat"], tuple(field.code for field in fields), geographies)
    control = _selected_rows(paths["B01001.dat"], _AGE_CODES, geographies)
    positions = {field.line: i for i, field in enumerate(fields) if field.kind == "E"}
    groups = tuple(tuple(positions[start + 28 * sex + age] for start in (5, 14, 23))
                   for sex in range(len(_SEXES)) for age in range(len(AGES)))
    for geo_id, (_, row) in source.items():
        observed = tuple(sum(int(row[index]) for index in group) for group in groups)
        _require(observed == tuple(map(int, control[geo_id][1])),
                 f"Census school participation and age estimates differ for {geo_id}")
    ordered = sorted(counties)
    arrays = {
        "county_fips": pa.array([geo_id.removeprefix(_COUNTY) for geo_id in ordered], type=pa.string()),
        "county_name": pa.array([counties[geo_id] for geo_id in ordered], type=pa.string()),
        "source_record": pa.array([source[geo_id][0] for geo_id in ordered], type=pa.int64()),
    }
    for i, field in enumerate(fields):
        tokens = [source[geo_id][1][i] for geo_id in ordered]
        arrays[field.name] = pa.array(list(map(int, tokens)), type=pa.int64())
        arrays[f"{field.name}_raw"] = pa.array(tokens, type=pa.string())
        arrays[f"{field.name}_status"] = pa.array(["observed"] * len(ordered), type=pa.string())
    return fields, pa.table(arrays)


def materialize_acs_county_participation(inputs: Path, output: Path, *, year: int = 2024) -> Path:
    """Verify original bytes, check every county, and atomically publish a local native child."""
    from .analytical import write_leaf_artifact

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if type(year) is not int or year not in YEARS:
        raise ValueError(f"Select a reviewed ACS edition ending in {', '.join(map(str, YEARS))}.")
    reviewed = _registry()[str(year)]
    sources = reviewed["sources"]
    digests = [source["sha256"] for source in sources.values()]
    edition = str(year)
    period = DataPeriod("calendar_year_range", year - 4, year)
    source_url = f"https://data.census.gov/table/ACSDT5Y{year}.B14003?g=040XX00US48.050XX"
    metadata = DatasetMetadata(title="ACS five-year county school enrollment, Table B14003",
                               version=edition, publisher=_CENSUS, period=period, source_url=source_url,
                               published_at=reviewed["published_at"], notes=_NOTES)
    with TemporaryDirectory(prefix=".acs-texas-counties-", dir=output.parent) as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        named_acquisitions = {}
        paths = {}
        for name, source in sources.items():
            original = inputs / name
            _require(original.is_file() and not original.is_symlink(), f"Missing retained Census source {name}")
            instant = datetime.fromisoformat(source["retrieved_utc"])
            named_acquisitions[name] = store.record_acquisition(
                original, ResolvedDataset(DATASET, "data", year, year, "", metadata),
                downloaded_at=instant, recorded_at=instant, requested_url=source["url"],
            )
            acquisition = store.read_record(named_acquisitions[name])
            _require((acquisition["artifact"]["sha256"], acquisition["artifact"]["size_bytes"])
                     == (source["sha256"], source["bytes"]), f"Published Census bytes differ from reviewed input {name}")
            paths[name] = store.verify_artifact(source["sha256"])
        acquisitions = list(named_acquisitions.values())
        fields, table = _replay(paths, year)
        mapping = stage / f"b14003-{edition}-columns.json"
        mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
            "dataset": DATASET, "edition": edition, "source_only": True, "tables": [{
                "table": TABLE, "metric_period": period.to_dict(), "input_sha256s": digests,
                "source_schema_sha256": source_schema_fingerprint([field.label for field in fields],
                                                                   [field.code for field in fields]),
                "fields": [
                    {"code": field.code, "label": field.label, "field": field.name, "position": position,
                     "disposition": "fact", "dictionary_status": "documented", "publisher_type": "integer",
                     "publisher_description": field.label}
                    for position, field in enumerate(fields, 1)
                ],
            }],
        }]}) + "\n", encoding="utf-8")
        mapping_id = store.record_acquisition(mapping, ResolvedDataset(
            f"reference:{DATASET}:b14003_projection", "reference", year, year, "", metadata,
        ))
        config = {"path": f"provenance/objects/{sources['B14003.dat']['sha256']}",
                  "reader": {"profiles": {"source": {"column_schema": mapping.name}}},
                  "metadata": {**metadata.to_dict(), "metrics": {
                      field.name: {"field": field.name, "period": period.to_dict(), "unit": "count"}
                      for field in fields
                  }, "references": [
                      {"reference_id": "census_b14003_dictionary", "role": "data_dictionary",
                       "url": sources["B14003.json"]["url"], "provenance_ids": [named_acquisitions["B14003.json"]]},
                      {"reference_id": "projection", "role": "schema", "path": mapping.name,
                       "reviewed_sha256": file_identity(mapping)["sha256"], "provenance_ids": [mapping_id]},
                  ]}}
        config_path = stage / "inputs.json"
        cfg = load_config_bytes(canonical_json({"data_sources": {DATASET: {edition: config}}}).encode(), path=config_path)
        recorder = BuildRecorder(cfg, store)
        source = cfg.resolve_dataset(DATASET, year, exact=True, reader_profile="source")
        key = EditionKey(DATASET, edition, EditionKey.source_revision(tuple(digests)), "county", TABLE,
                         "one row per county_fips")
        recipe = {"operation": "retain_acs_b14003_county_age_5_to_17_estimates_and_moes",
                  "county_code": "US Census FIPS", "source_record": "1-based B14003 file line including header",
                  "age_control": "B01001 by sex and age, Texas and all 254 counties"}
        support = {"fields": {field.name: {"raw": f"{field.name}_raw", "status": f"{field.name}_status"}
                              for field in fields}, "context": ["county_fips", "county_name", "source_record"]}
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        declaration = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
            columns=table.column_names, key_columns=["county_fips"], rows=table.num_rows, inputs=digests,
            recipe=recipe, toolchain=toolchain, column_support=support)
        contract = canonical_json(declaration)
        leaf = stage / f"{sha256(contract.encode()).hexdigest()}.parquet"
        artifact = write_leaf_artifact(leaf, table.to_batches(), contract=declaration, batch_bytes=1024**2)
        processing = store.record_processing(dataset=DATASET, inputs=[*acquisitions, mapping_id],
            outputs={"leaf": leaf}, processor=__name__, code_version=recorder.processor_sha256,
            parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
            validation={"counties": table.num_rows, "publisher_cells": table.num_rows * len(fields),
                        "b01001_county_checks": table.num_rows, "b01001_state_checks": 1})
        reference = ArtifactRef(key, artifact["sha256"], artifact["size_bytes"], leaf.name, contract, processing, "leaf")
        recorder.record_edition(key, source, artifacts=[reference], acquisition_ids=acquisitions)
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        release.verify()
        store.verify_record_closure([processing])
        view = release.table(key)
        _require(view.to_arrow().select(table.column_names).equals(table),
                 "County participation native query differs from the exact publisher cells")
        _require(view.release.catalog.metadata(DATASET, edition=key).period == period,
                 "County participation native metadata differs from the five-year period")
        _install_candidate(stage, output)
    return output / "release.json"


def _county_key(release: DataRelease) -> EditionKey:
    rows = tuple(release.catalog.editions(include_metadata=False))
    _require(len(rows) == 1, "Expected one county participation edition")
    key = EditionKey.from_dict({name: value for name, value in rows[0].items() if name != "edition_id"})
    _require((key.dataset, key.scope, key.table, key.grain)
             == (DATASET, "county", TABLE, "one row per county_fips") and key.edition in tuple(map(str, YEARS)),
             "Unexpected ACS county participation edition")
    return key


def county_witness_roots(release: DataRelease) -> list[str]:
    record = release.table(_county_key(release)).provenance().to_dict()
    return [source["record_id"] for source in record["edition_acquisitions"]]


def qualify_county_participation(release: DataRelease, store: ProvenanceStore) -> dict:
    """Reconcile the registered native release with its retained publisher files."""
    key = _county_key(release)
    reviewed = _registry()[key.edition]
    _require(release.offline and release.manifest_sha256 == reviewed.get("manifest_sha256"),
             "Select a reviewed offline ACS county participation manifest")
    view = release.table(key)
    provenance = view.provenance().to_dict()
    closure = store.verify_record_closure([provenance["artifact"]["processing_receipt"]])
    receipts = {entry["artifact_sha256"]: closure[entry["record_id"]] for entry in provenance["edition_acquisitions"]}
    sources = reviewed["sources"]
    _require(len(receipts) == len(sources) and set(receipts) == {entry["sha256"] for entry in sources.values()},
             "ACS county acquisition does not match the reviewed inputs")
    paths = {}
    for name, source in sources.items():
        receipt = receipts[source["sha256"]]
        _require((receipt["requested_url"], receipt["artifact"]["size_bytes"]) == (source["url"], source["bytes"]),
                 f"ACS county acquisition differs for {name}")
        paths[name] = store.verify_artifact(source["sha256"])
    fields, expected = _replay(paths, int(key.edition))
    years = DataPeriod("calendar_year_range", int(key.edition) - 4, int(key.edition))
    metadata = release.catalog.metadata(DATASET, edition=key)
    _require(metadata.period == years and all(metadata.metrics[field.name].period == years for field in fields),
             "ACS county measurement period differs from the publisher window")
    _require(view.to_arrow().select(expected.column_names).equals(expected),
             "ACS county native values differ from the original publisher cells")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "build_id": release.build_id, "dataset": DATASET, "scope": "county",
            "period": years.to_dict(), "counties": expected.num_rows,
            "publisher_cells": expected.num_rows * len(fields), "age_sex_controls": 6 * (expected.num_rows + 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publisher_inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, choices=YEARS, default=2024)
    args = parser.parse_args()
    manifest = materialize_acs_county_participation(args.publisher_inputs, args.output, year=args.year)
    print(canonical_json({"path": str(manifest), **file_identity(manifest)}))


if __name__ == "__main__":
    main()
