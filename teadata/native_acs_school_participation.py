"""Qualify literal Texas ACS school enrollment cells from retained Census files."""

from __future__ import annotations

import csv
import json
import platform
import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from zipfile import ZipFile

from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DataPeriod, DatasetMetadata, EditionKey, ResolvedDataset, STATEWIDE_SINGLETON_GRAIN
from .manifest import BuildRecorder, ContractError, canonical_json, file_identity
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .teadata_config import load_config_bytes

if TYPE_CHECKING:
    import pyarrow as pa

DATASET = "acs_state_school_participation"
TABLE = "school_enrollment_ages_5_to_17"
YEARS = (*range(2012, 2020), *range(2021, 2026))
AGES = ("5 to 9 years", "10 to 14 years", "15 to 17 years")
CATEGORIES = (
    ("Enrolled in public school", (4, 5, 6)),
    ("Enrolled in private school", (13, 14, 15)),
    ("Not enrolled in school", (22, 23, 24)),
)
LINES = tuple((line, category, age) for category, indices in CATEGORIES for line, age in zip(indices, AGES, strict=True))
NOTES = (
    "Standard one-year ACS survey estimates for Texas residents ages 5 to 17. "
    "Public school includes public charter schools. The ACS private category includes reported home schooling. "
    "Add the three public age estimates for the numerator and all nine estimate cells for the denominator. "
    "Margins of error apply to individual cells at 90% confidence; an interval for the derived share is unavailable. "
    "The standard 2020 one-year estimate was not published."
)
_CENSUS = "United States Census Bureau"


@dataclass(frozen=True, slots=True)
class _Cell:
    code: str
    label: str
    literal: str
    column: str

    @property
    def field(self) -> str:
        return self.code.lower()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _review() -> dict[str, Any]:
    return json.loads(files("teadata").joinpath("reference_cases/acs_school_participation.json").read_text())


def reviewed_acs_participation(pin: str) -> bool:
    return pin == _review()["manifest_sha256"]


def _ordered_inputs(year: int) -> tuple[str, ...]:
    base = ("zip", "lookup", "geo") if year < 2018 else ("dat", "dict.json")
    checks = ("detailed.dat", "detailed.json", "age.dat", "age.json") if year >= 2024 else ()
    return tuple(f"{year}.{suffix}" for suffix in (*base, *checks))


def _check_file(path: Path, source: dict[str, Any]) -> None:
    _require(path.is_file() and not path.is_symlink(), f"Missing retained Census source {path.name}")
    identity = file_identity(path)
    _require((identity["sha256"], identity["size_bytes"]) == (source["sha256"], source["bytes"]),
             f"Published Census bytes differ from reviewed input {path.name}")


def _texas_row(path: Path) -> tuple[int, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="|")
        fields = reader.fieldnames or []
        _require(bool(fields) and fields[0].lstrip("#") == "GEO_ID" and len(set(fields)) == len(fields),
                 "Changed Census summary file header")
        (row,) = [(i, item) for i, item in enumerate(reader, 2)
                  if item[fields[0]] in {"0400000US48", "04000US48"}]
    _require(None not in row[1] and all(value is not None for value in row[1].values()),
             "Texas Census row does not match its header")
    return row


def _label(value: str) -> str:
    return value.strip(": ").casefold()


def _detailed_cell(raw: dict[str, str], table: str, line: int, kind: str) -> tuple[str, str]:
    candidates = (f"{table}_{line:03d}{kind}", f"{table}_{kind}{line:03d}")
    (column,) = (name for name in candidates if name in raw)
    token = raw[column]
    _require(re.fullmatch(r"[0-9]+", token) is not None, f"Invalid Texas Census token for {column}")
    return column, token


def _modern(year: int, paths: dict[str, Path]) -> tuple[tuple[_Cell, ...], dict[str, Any]]:
    source_row, raw = _texas_row(paths[f"{year}.dat"])
    variables = json.loads(paths[f"{year}.dict.json"].read_bytes())["variables"]
    cells = []
    for line, category, age in LINES:
        for kind, qualifier in (("E", "Estimate"), ("M", "Margin of Error")):
            code = f"C14003_{line:03d}{kind}"
            label = variables[code]["label"].split("!!")
            _require(label[0] == qualifier and list(map(_label, label[-2:])) == [_label(category), age],
                     f"Census dictionary changed for {year} {code}")
            column, token = _detailed_cell(raw, "C14003", line, kind)
            cells.append(_Cell(code, f"{category}, {age}, {qualifier.lower()}", token, column))
    return tuple(cells), {"geoid": "0400000US48", "source_record": source_row}


def _archive(year: int, paths: dict[str, Path]) -> tuple[tuple[_Cell, ...], dict[str, Any]]:
    with paths[f"{year}.lookup"].open(encoding="cp1252", newline="") as stream:
        table = [row for row in csv.reader(stream) if len(row) >= 9 and row[1] == "C14003"]
    _require(bool(table) and table[0][5].strip() == "28 CELLS", "Changed ACS archive sequence layout")
    sequence, position = int(table[0][2]), int(table[0][4])
    labels = {}
    category = ""
    for row in table:
        if row[3].strip().isdigit():
            line = int(row[3])
            if line in {2, 11, 20}:
                category = row[7]
            labels[line] = (_label(category), _label(row[7]))
    with paths[f"{year}.geo"].open(encoding="cp1252", newline="") as stream:
        (geo,) = [row for row in csv.reader(stream) if len(row) > 10 and row[2:4] == ["040", "00"] and row[9] == "48"]

    with ZipFile(paths[f"{year}.zip"]) as archive:
        selected = {}
        for kind, prefix in (("E", "e"), ("M", "m")):
            (member,) = (name for name in archive.namelist() if name.startswith(prefix))
            with TextIOWrapper(archive.open(member), encoding="ascii", newline="") as stream:
                (row,) = [row for row in csv.reader(stream) if row[2] == "tx" and row[5] == geo[4]]
            _require(int(row[4]) == sequence, "Wrong Texas Census sequence")
            selected[kind] = (member, row)

    cells = []
    for line, category, age in LINES:
        _require(labels[line] == (_label(category), age), f"Census archive dictionary changed for {year} line {line}")
        for kind, qualifier in (("E", "estimate"), ("M", "margin of error")):
            member, row = selected[kind]
            position_one_based = position + line - 1
            token = row[position_one_based - 1]
            _require(re.fullmatch(r"[0-9]+", token) is not None, f"Invalid Census input in {year} line {line}")
            cells.append(_Cell(f"C14003_{line:03d}{kind}", f"{category}, {age}, {qualifier}", token,
                               f"{member}, column {position_one_based}"))
    return tuple(cells), {"geoid": "04000US48", "logical_record_number": geo[4], "sequence": sequence}


def _independent_counts(year: int, paths: dict[str, Path], cells: tuple[_Cell, ...]) -> None:
    estimate = {int(cell.code[-4:-1]): int(cell.literal) for cell in cells if cell.code.endswith("E")}
    _, details = _texas_row(paths[f"{year}.detailed.dat"])
    variables = json.loads(paths[f"{year}.detailed.json"].read_bytes())["variables"]
    for line, category, age in LINES:
        total = 0
        for offset in (0, 28):
            detail = line + 1 + offset
            label = variables[f"B14003_{detail:03d}E"]["label"].split("!!")[-2:]
            _require(list(map(_label, label)) == [_label(category), age], "Census B14003 dictionary differs")
            total += int(_detailed_cell(details, "B14003", detail, "E")[1])
        _require(total == estimate[line], f"Census C14003 and B14003 disagree in {year} line {line}")
    _, population = _texas_row(paths[f"{year}.age.dat"])
    variables = json.loads(paths[f"{year}.age.json"].read_bytes())["variables"]
    counts = []
    for offset in (0, 24):
        for line, age in zip((4, 5, 6), AGES, strict=True):
            index = line + offset
            _require(_label(variables[f"B01001_{index:03d}E"]["label"].split("!!")[-1]) == age,
                     "Census B01001 dictionary differs")
            counts.append(int(_detailed_cell(population, "B01001", index, "E")[1]))
    _require(sum(counts) == sum(estimate.values()), f"Census C14003 and B01001 age totals disagree in {year}")


def _observed(year: int, paths: dict[str, Path]) -> tuple[tuple[_Cell, ...], dict[str, Any]]:
    cells, locator = _archive(year, paths) if year < 2018 else _modern(year, paths)
    if year >= 2024:
        _independent_counts(year, paths, cells)
    return cells, {**locator, "table": "C14003", "columns": {cell.field: cell.column for cell in cells}}


def _arrow(cells: tuple[_Cell, ...]) -> pa.Table:
    import pyarrow as pa

    arrays = {}
    for cell in cells:
        arrays[cell.field] = pa.array([int(cell.literal)], type=pa.int64())
        arrays[f"{cell.field}_raw"] = pa.array([cell.literal], type=pa.string())
        arrays[f"{cell.field}_status"] = pa.array(["observed"], type=pa.string())
    return pa.table(arrays)


def _prepare(year: int, inputs: Path, reviewed: dict[str, Any], stage: Path, store: ProvenanceStore):
    sources = {name: reviewed[name] for name in _ordered_inputs(year)}
    paths = {name: inputs / name for name in sources}
    period = DataPeriod("calendar_year", year=year)
    title = f"{year} ACS 1-year school enrollment, Table C14003"
    url = f"https://data.census.gov/table/ACSDT1Y{year}.C14003?g=040XX00US48"
    acquisitions = []
    digests = []
    for name, source in sources.items():
        path = paths[name]
        _check_file(path, source)
        instant = datetime.fromisoformat(source["retrieved_utc"])
        acquisition = store.record_acquisition(
            path, ResolvedDataset(DATASET, "data", year, year, "",
                                  DatasetMetadata(title=title, publisher=_CENSUS, version=str(year), period=period)),
            downloaded_at=instant, recorded_at=instant, requested_url=source["url"],
        )
        acquisitions.append(acquisition)
        digests.append(source["sha256"])
    cells, locator = _observed(year, paths)
    headers = [{"code": cell.code, "label": cell.label, "field": cell.field, "position": index,
                "disposition": "fact", "dictionary_status": "documented", "publisher_type": "integer",
                "publisher_description": cell.label} for index, cell in enumerate(cells, 1)]
    mapping = stage / f"acs-c14003-{year}.json"
    mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
        "dataset": DATASET, "edition": str(year), "source_only": True, "tables": [{
            "table": TABLE, "metric_period": period.to_dict(), "fields": headers, "input_sha256s": digests,
            "source_schema_sha256": source_schema_fingerprint([item.label for item in cells], [item.code for item in cells]),
        }],
    }]}) + "\n", encoding="utf-8")
    mapping_receipt = store.record_acquisition(mapping, ResolvedDataset(
        f"reference:{DATASET}:c14003_projection", "reference", year, year, "",
        DatasetMetadata(title="ACS C14003 age and school type projection", version=str(year), period=period)))
    config = {
        "path": f"provenance/objects/{digests[0]}",
        "reader": {"profiles": {"source": {"column_schema": mapping.name}}},
        "metadata": {
            "title": title, "version": str(year), "source_url": url, "publisher": _CENSUS, "notes": NOTES,
            "period": period.to_dict(),
            "references": [{"reference_id": "c14003_projection", "role": "schema", "title": "ACS C14003 projection",
                            "path": mapping.name, "reviewed_sha256": file_identity(mapping)["sha256"],
                            "provenance_ids": [mapping_receipt]}],
            "metrics": {cell.field: {"field": cell.field, "period": period.to_dict(), "unit": "count"} for cell in cells},
        },
    }
    return config, cells, locator, acquisitions, digests, mapping_receipt


def materialize_acs_participation(inputs: Path, output: Path) -> Path:
    """Compile the exact reviewed public Census sources into an offline analytical child."""
    from .analytical import write_leaf_artifact

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    reviewed = _review()["sources"]
    with TemporaryDirectory(prefix=".acs-school-participation-", dir=output.parent) as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        editions = {year: _prepare(year, inputs, reviewed, stage, store) for year in YEARS}
        cfg_file = stage / "inputs.json"
        cfg_file.write_text(canonical_json({"data_sources": {DATASET: {
            str(year): prepared[0] for year, prepared in editions.items()
        }}}) + "\n", encoding="utf-8")
        cfg = load_config_bytes(cfg_file.read_bytes(), path=cfg_file)
        recorder = BuildRecorder(cfg, store)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow")}
        for year, (_, cells, locator, acquisitions, digests, mapping_receipt) in editions.items():
            source = cfg.resolve_dataset(DATASET, year, exact=True, reader_profile="source")
            key = EditionKey(DATASET, str(year), EditionKey.source_revision(tuple(digests)), "state", TABLE,
                             STATEWIDE_SINGLETON_GRAIN)
            table = _arrow(cells)
            recipe = {"operation": "retain_texas_acs_c14003_age_5_to_17_estimates_and_moes", "publisher_coordinates": locator}
            support = {"fields": {cell.field: {"raw": f"{cell.field}_raw", "status": f"{cell.field}_status"}
                                   for cell in cells}, "context": []}
            declaration = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=[], rows=1, inputs=digests, recipe=recipe,
                toolchain=toolchain, column_support=support)
            encoded = canonical_json(declaration)
            leaf = stage / f"{sha256(encoded.encode()).hexdigest()}.parquet"
            artifact = write_leaf_artifact(leaf, table.to_batches(), contract=declaration, batch_bytes=1024**2)
            processing = store.record_processing(dataset=DATASET, inputs=[*acquisitions, mapping_receipt], outputs={"leaf": leaf},
                processor=__name__, code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation={"rows": 1, "observed": len(cells)})
            reference = ArtifactRef(key, artifact["sha256"], artifact["size_bytes"], leaf.name, encoded, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[reference], acquisition_ids=acquisitions)
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        qualify_acs_participation(release, store, require_registered=False)
        _install_candidate(stage, output)
    return output / "release.json"


def qualify_acs_participation(release: DataRelease, store: ProvenanceStore, *, require_registered: bool = True) -> dict[str, Any]:
    """Replay source cells, calendar periods, provenance, and the alternative Census tables."""
    reviewed = _review()
    _require(release.offline and (not require_registered or reviewed["manifest_sha256"] == release.manifest_sha256),
             "Select the reviewed offline ACS participation manifest")
    release.verify()
    records = release.catalog.editions(include_metadata=False)
    keys = [EditionKey.from_dict({name: value for name, value in record.items() if name != "edition_id"}) for record in records]
    _require(len(keys) == len(YEARS) and {key.edition for key in keys} == set(map(str, YEARS))
             and all((key.dataset, key.scope, key.table) == (DATASET, "state", TABLE) for key in keys),
             "ACS participation differs from the reviewed scope or years")
    for key in keys:
        year = int(key.edition)
        sources = {name: reviewed["sources"][name] for name in _ordered_inputs(year)}
        view = release.table(key)
        provenance = view.provenance().to_dict()
        closure = store.verify_record_closure([provenance["artifact"]["processing_receipt"]])
        receipts = {value["artifact_sha256"]: value for value in provenance["edition_acquisitions"]}
        _require(set(receipts) == {value["sha256"] for value in sources.values()}, "Missing or extra Census acquisition")
        paths = {}
        for name, source in sources.items():
            original = closure[receipts[source["sha256"]]["record_id"]]
            _require((original["artifact"]["sha256"], original["requested_url"], original["method"])
                     == (source["sha256"], source["url"], "download"), "ACS receipt differs from reviewed source")
            paths[name] = store.verify_artifact(source["sha256"])
        cells, locator = _observed(year, paths)
        meta = release.catalog.metadata(DATASET, edition=key)
        period = DataPeriod("calendar_year", year=year)
        _require(meta.period == period and all(meta.metrics[cell.field].period == period for cell in cells),
                 "ACS source observations require exact calendar periods")
        processed = closure[provenance["artifact"]["processing_receipt"]]
        _require(processed["parameters"]["recipe"]["publisher_coordinates"] == locator,
                 "ACS source coordinates differ from the publisher file")
        expected = _arrow(cells)
        _require(view.to_arrow().select(expected.column_names).equals(expected), "ACS source query differs from publisher facts")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, "build_id": release.build_id,
            "dataset": DATASET, "scope": "state", "calendar_years": list(YEARS), "publisher_cells": 18 * len(YEARS),
            "independent_witness_years": [2024, 2025]}


def acs_witness_roots(release: DataRelease) -> list[str]:
    return list(dict.fromkeys(
        root["record_id"] for entry in release.catalog.editions(include_metadata=False)
        for root in release.table(EditionKey.from_dict({key: value for key, value in entry.items() if key != "edition_id"}))
                           .provenance().to_dict()["edition_acquisitions"]
    ))
