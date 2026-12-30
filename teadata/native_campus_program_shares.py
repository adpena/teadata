"""Offline TAPR STUD enrollment evidence, separate from October PEIMS counts.

Build privately for source reconciliation. There is deliberately no production
manifest pin or scientific admission while cross-report differences remain.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset_metadata import ArtifactRef, EditionKey
from .manifest import ContractError, file_identity
from .native_membership_groups import _StudProjection, _check_stud_table, _stage_stud
from .native_tapr_campus_enrollment import _inputs, _rows, _source
from .native_tapr_membership_history import (
    _RECORD, _Selection, _input, _publish_student_tables, _require, _retain, _student_support,
)
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate

DATASET = "campus_tapr_student_enrollment"
_TABLE = "student_enrollment"
_GROUPS = {
    "ECO": ("economically_disadvantaged", "Economically Disadvantaged"),
    "RSK": ("at_risk", "At-Risk"),
    "DSL": ("students_w_dyslexia", "Students w/ Dyslexia"),
    "FOS": ("foster_care", "Foster Care"),
    "GIF": ("gifted_and_talented_education", "Gifted and Talented Education"),
    "HOM": ("homeless", "Homeless"),
    "MLC": ("military_connected", "Military Connected"),
    "504": ("section_504_students", "Section 504 Students"),
    "TT1": ("title_i", "Title I"),
}
_DEMOGRAPHICS = {
    "BLA": ("african_american", "African American"),
    "HIS": ("hispanic", "Hispanic"),
    "WHI": ("white", "White"),
    "IND": ("american_indian", "American Indian"),
    "ASI": ("asian", "Asian"),
    "PCI": ("pacific_islander", "Pacific Islander"),
    "TWO": ("two_or_more_races", "Two or More Races"),
    "LEP": ("eb_students_el", "EB Students/EL"),
    "SPE": ("special_education", "Special Education"),
}
_EXPANDED = "campus_enrollment_programs_and_demographics_v1"
_ORDER = ("BLA", "HIS", "WHI", "IND", "ASI", "PCI", "TWO", "ECO", "504", "LEP",
          "DSL", "FOS", "HOM", "TT1", "MLC", "RSK", "GIF", "SPE")


def _codes(expanded: bool) -> dict[str, str]:
    groups = _GROUPS | _DEMOGRAPHICS if expanded else _GROUPS
    return {"enrollment_total_students_count": "CPNTALLC", **{
        f"enrollment_{name}_{unit}": f"CPNT{suffix}{unit[0].upper()}"
        for suffix, (name, _) in groups.items() for unit in ("count", "percent")
    }}



# Original Austin ISD copies of TEA campus reports, keyed by measurement year.
_CONTROLS = {
    2020: {
        "227901002": "1f140bda7f72d006d8b29238ec930bae295b0a96531b0c4bc2aa40015f102b7f",
        "227901025": "2be52fbca98437fb95a764b726b59199ca8de7beb64e267e43c5f74d2108e519",
        "227901154": "685ccec30210371da0003ebac7cab652b86d08e8d5618325fc687dc496adde8e",
    },
    2021: {
        "227901002": "e03f580256e4781751dec420000057317e3e0383bf6cecebeb11a8b70730d1a1",
        "227901154": "9950a4ced11719ebac95154e4579a2c4e2644b8eafb70549b35b32b8e6ece11b",
    },
    2022: {
        "227901002": "3cb8d913c5cc156b6023534d18bf2c91cbab29e849a030e423cd6b33761afb16",
        "227901154": "0c6f352e9ef02a9d3f67240ca8f64ba9d934958c6bd74e97eff69e1292983170",
    },
    2023: {
        "227901002": "89d8b7262accb8f71858bde06a945bba22be76accf3f42bd01833b1aded7e456",
        "227901154": "dad53e046cd1d9eba8c0f91435980d6bd79cb20a1dd7e303a69a724f133fbe8d",
    },
    2024: {
        "227901002": "064868366d6fe5e45fa80719ce9d73a1c50690e3df30ee586a09153f398d6e67",
        "227901154": "74cde322b8909c6af75c789b14234db6deccc33e3ff1f1bd2e511c4218efee4b",
    },
    2025: {
        "227901002": "60220052e81054f1d304588837b2e26dd21561d0fd54398d4e83e56f0373c0cd",
        "227901154": "a8eeb7e701ddb39fc18b438cad686d2adff3ebe167113f5373e87884971788c0",
    },
}


def _printed_value(token: str, *, percent: bool) -> Decimal:
    pattern = r"[0-9]+\.[0-9]%" if percent else r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    _require(bool(re.fullmatch(pattern, token)), f"Unexpected enrollment control token {token!r}")
    return Decimal(token.replace(",", "").removesuffix("%"))


def _printed_cells(text: str, year: int, campus: str, *, expanded: bool = False,
                   benchmarks: bool = False) -> dict[str, Decimal]:
    """Read campus enrollment and optionally the adjacent district and Texas columns."""
    period = f"{year - 1}-{year % 100:02d}"
    labels = {label: code for code, (_, label) in _GROUPS.items()}
    labels["Gifted & Talented Education"] = "GIF"
    labels["Total Students"] = "ALL"
    if expanded:
        labels.update({label: code for code, (_, label) in _DEMOGRAPHICS.items()})
        if year == 2020:
            labels["English Learners (EL)"] = labels.pop("EB Students/EL")
    found: dict[str, Decimal] = {}
    distinct: set[str] = set()
    for page in text.split("\f"):
        lines = [" ".join(line.split()) for line in page.splitlines()]
        heading = "Student Information Count Percent District State Count Percent District State"
        if heading not in lines:
            continue
        pos = lines.index(heading)
        header = " ".join(lines[:pos])
        _require(bool(re.search(rf"\b{campus}\b", header)) and period in header
                 and sum(bool(re.fullmatch(r"[- ]*Membership[- ]+Enrollment[- ]*", line))
                         for line in lines[:pos]) == 1,
                 f"Unexpected report identity or column order for {campus} in {year}")
        for line in lines[pos + 1:]:
            cells = line.rsplit(" ", 8)
            if len(cells) != 9 or cells[0] not in labels:
                continue
            group = labels[cells[0]]
            code = f"CPNT{group}"
            _require(code + "C" not in found, f"Duplicate {group} enrollment in campus report")
            found[code + "C"] = _printed_value(cells[5], percent=False)
            share = _printed_value(cells[6], percent=True)
            if group != "ALL":
                found[code + "P"] = share
            if benchmarks:
                # Only the total is a count in the two printed comparison columns.
                for i, prefix in enumerate(("D", "S")):
                    value = _printed_value(cells[7 + i], percent=group != "ALL")
                    if value != _printed_value(cells[3 + i], percent=group != "ALL"):
                        distinct.add(prefix)
                    found[prefix + "PNT" + group + ("C" if group == "ALL" else "P")] = value
    expected = set(_codes(expanded).values())
    if benchmarks:
        _require(distinct == {"D", "S"}, f"Indistinguishable membership columns for {campus} in {year}")
        expected |= {p + c[1:] for p in ("D", "S") for c in expected if c.endswith(("ALLC", "P"))}
    _require(found.keys() == expected, f"Incomplete enrollment control for {campus} in {year}")
    return found


def _controls(store: ProvenanceStore, year: int, *, expanded: bool,
              benchmarks: bool = False) -> dict[str, dict[str, Decimal]]:
    controls = {}
    for campus, receipt in _CONTROLS[year].items():
        pdf = _input(store, receipt, year)
        text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], timeout=30).decode()
        controls[campus] = _printed_cells(text, year, campus, expanded=expanded, benchmarks=benchmarks)
    return controls


def _projection(store: ProvenanceStore, year: int, *, expanded: bool) -> _StudProjection:
    import pyarrow as pa

    _require(year in _CONTROLS, "No reviewed TAPR campus enrollment controls for this year")
    source, path, dictionary = _inputs(year, store, store)
    controls = _controls(store, year, expanded=expanded)
    codes = _codes(expanded)
    names = {code: name for name, code in codes.items()}
    record = 2 if year >= 2024 else 1
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        labels = next(reader) if record == 2 else None
        header = next(reader)
    selection = _Selection(year, "campus", "campus_tapr_student_profile", "enrollment_total_students_count",
                           source.csv_receipt, record, header.index("CPNTALLC") + 1, source.campuses, {}, _TABLE)
    data: dict[str, list] = {"campus_number": [], "tapr_raw_campus_number": [], _RECORD: []}
    for field in codes:
        data[field], data["tapr_raw_" + field] = [], []
    columns = [{"field": "campus_number", "code": "CAMPUS", "label": labels[0] if labels else header[0],
                "disposition": "identity", "dictionary_status": "not_applicable",
                "publisher_type": None, "publisher_description": None}]
    for fields, row in _rows(source, path, dictionary, complete=True):
        if not data[_RECORD]:
            columns.extend({"field": names[f.code], "code": f.code, "label": f.csv_label if labels else f.code,
                            "disposition": "fact", "dictionary_status": "documented",
                            "publisher_type": "Numeric" if year < 2024 else "Number",
                            "publisher_description": f.description} for f in fields if f.code in names)
        data["campus_number"].append(row.campus)
        data["tapr_raw_campus_number"].append(row.raw_campus)
        data[_RECORD].append(row.line)
        selected = {cell.field.code: cell for cell in row.cells if cell.field.code in names}
        _require(selected.keys() == names.keys(), f"Incomplete campus enrollment row {row.line}")
        if row.campus in controls:
            _require(controls.pop(row.campus) == {k: v.value for k, v in selected.items()},
                     f"Printed enrollment differs for {row.campus} in {year}")
        for code, cell in selected.items():
            name = names[code]
            data[name].append(cell.value)
            data["tapr_raw_" + name].append(cell.raw)
    _require(not controls, "Missing campus control in STUD")
    arrays = {name: pa.array(values, type=pa.decimal128(4, 1) if name in codes and name.endswith("_percent")
                             else None) for name, values in data.items()}
    observed = pa.repeat(pa.scalar("observed"), source.campuses)
    arrays.update({"tapr_status_" + name: observed for name in codes})
    table = pa.table(arrays)
    if expanded:
        # Keep the wider projection within the existing 8 MiB leaf limit.
        table = pa.Table.from_batches(table.to_batches(max_chunksize=4096))
    return _StudProjection(selection, selection.edition_key(source.csv_sha256), source.csv_sha256,
                           header, columns, table)


def export_columns(release: DataRelease, artifact: ArtifactRef, headers: list[dict]) -> dict[str, str] | None:
    key = artifact.edition
    if key.dataset != DATASET:
        return None
    if key.edition not in {str(y) for y in _CONTROLS}:
        raise ContractError("Unknown campus STUD enrollment edition")
    source = _source(int(key.edition))
    records = release.catalog.acquisitions(DATASET, edition=key)
    _require(len(records) == 1, "Expected one campus enrollment source")
    # Both layouts use exactly the same raw CSV. Bind the shape independently
    # of the supplied headers, including for the original unmarked projection.
    parameters = records[0]["parameters"]
    expanded = "projection_id" in parameters
    _require(not expanded or parameters["projection_id"] == _EXPANDED, "Unknown campus enrollment projection")
    fields = _codes(expanded)
    expected = {"campus_number": "CAMPUS", **fields}
    order = (group for group in _ORDER if expanded or group in _GROUPS)
    codes = ["CAMPUS", "CPNTALLC", *(f"CPNT{group}{unit}" for group in order for unit in "CP")]
    _require(key.scope == "campus" and key.table == _TABLE
             and key.revision_sha256 == EditionKey.source_revision((source.csv_sha256,))
             and records[0]["artifact"]["sha256"] == source.csv_sha256
             and parameters["original_publisher_receipt"] == source.csv_receipt
             and len(headers) == len(expected) and {r["field"]: r["code"] for r in headers} == expected
             and [r["code"] for r in headers] == codes
             and set(artifact.public_columns) == expected.keys()
             and artifact.contract["key_columns"] == ["campus_number"]
             and artifact.contract["column_support"] == _student_support(["campus_number"], tuple(fields)),
             "Unverified campus enrollment source or header binding")
    return {name: "tapr_raw_" + name for name in expected}


def _replay(release: DataRelease, projection: _StudProjection, retained: ProvenanceStore) -> None:
    view = release.table(projection.key)
    _check_stud_table(view.to_arrow(), projection.table, f"{projection.key.scope} enrollment")
    headers = view.header_records()
    expected = {f["field"]: f for f in projection.fields}
    _require(len(headers) == len(expected) and all(expected[h["field"]].items() <= h.items() for h in headers),
             "STUD enrollment definition or header mismatch")
    output = io.BytesIO()
    view.to_csv(output, restore_original_headers=True)
    output.seek(0)
    exported = csv.reader(io.TextIOWrapper(output, encoding="utf-8-sig", newline=""), strict=True)
    encoding = "utf-8-sig" if projection.key.scope == "campus" else "cp1252"
    with retained.verify_artifact(projection.digest).open(encoding=encoding, newline="") as stream:
        raw = csv.reader(stream, strict=True)
        if projection.selection.header_record == 2:
            next(raw)
        header = next(raw)
        positions = [header.index(h["code"]) for h in headers]
        _require(positions == sorted(positions) and next(exported) == [header[i] for i in positions]
                 and all(next(exported, None) == [row[i] for i in positions] for row in raw)
                 and next(exported, None) is None, "STUD enrollment CSV replay failed")


def prepare_campus_program_shares(*, sources: Sequence[ProvenanceStore], output: Path,
                                  include_demographic_shares: bool = False) -> Path:
    """Prepare six private editions atomically. Success grants no scientific admission."""
    if type(include_demographic_shares) is not bool:
        raise TypeError("include_demographic_shares must be a boolean.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".campus-stud-") as tmp:
        stage = Path(tmp)
        retained = ProvenanceStore(stage / "provenance")
        config: dict = {"data_sources": {}, "value_policies": {}}
        projections, prepared = [], []
        for year, reports in _CONTROLS.items():
            source = _source(year)
            closure = [source.csv_receipt, source.dictionary_receipt, *reports.values()]
            for receipt in closure:
                _retain(retained, sources, receipt)
            projection = _projection(retained, year, expanded=include_demographic_shares)
            projections.append(projection)
            prepared.append(_stage_stud(
                stage, retained, config, projection, source.dictionary_receipt, closure,
                _codes(include_demographic_shares), projection_id=_EXPANDED if include_demographic_shares else None,
            ))
        path = _publish_student_tables(stage, retained, config, prepared)
        release = DataRelease(path, offline=True, expected_sha256=file_identity(path)["sha256"])
        release.verify()
        for projection in projections:
            _replay(release, projection, retained)
        _install_candidate(stage, output)
    return output / "release.json"
